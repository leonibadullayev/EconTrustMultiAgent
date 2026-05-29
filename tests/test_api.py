"""API tests: health, async forecast submission, status polling, audit trace.

Runs entirely in-process: an isolated temp SQLite DB is configured and Celery is
bypassed via ``ECONTRUST_FORCE_INLINE`` so the forecast executes as a FastAPI
background task. A direct call to :func:`execute_forecast_job` gives a
deterministic full-pipeline assertion independent of background-task timing.
"""

from __future__ import annotations

import os
import tempfile

# Configure the environment BEFORE importing the app (module-level singletons).
os.environ["ECONTRUST_FORCE_INLINE"] = "1"
_DB_PATH = os.path.join(tempfile.gettempdir(), "econtrust_api_test.db")
if os.path.exists(_DB_PATH):
    os.remove(_DB_PATH)
os.environ["DATABASE_URL"] = f"sqlite:///{_DB_PATH}"

import config_loader  # noqa: E402

config_loader.get_config.cache_clear()

from fastapi.testclient import TestClient  # noqa: E402

from api.main import app  # noqa: E402
from tasks.worker import execute_forecast_job  # noqa: E402

client = TestClient(app)


def test_health():
    resp = client.get("/health")
    assert resp.status_code == 200
    data = resp.json()
    assert data["status"] == "ok"
    assert data["database_connected"] is True
    assert "retrieval" in data["enabled_agents"]
    assert "sentiment" in data["enabled_agents"]
    assert data["fusion_backend"] in {"torch", "numpy"}


def test_forecast_submit_and_status():
    resp = client.post("/forecast", json={"target": "inflation", "horizon": 1, "history_quarters": 40})
    assert resp.status_code == 202
    body = resp.json()
    job_id = body["job_id"]
    assert body["status"] == "PENDING"
    assert body["mode"] == "inline"

    status = client.get(f"/job/{job_id}/status")
    assert status.status_code == 200
    assert status.json()["status"] in {"PENDING", "RUNNING", "COMPLETED", "FAILED"}


def test_status_404_for_unknown_job():
    assert client.get("/job/does-not-exist/status").status_code == 404
    assert client.get("/audit/trace/does-not-exist").status_code == 404


def test_full_pipeline_via_execute_and_trace():
    """Deterministic end-to-end check independent of background scheduling."""
    job_id = "pytest-job"
    result = execute_forecast_job(job_id, {"target": "gdp_growth", "horizon": 1, "history_quarters": 40})
    assert result["final_prediction"] is not None
    assert result["num_voters"] >= 1

    status = client.get(f"/job/{job_id}/status").json()
    assert status["status"] == "COMPLETED"
    assert status["result"]["final_prediction"] is not None

    trace = client.get(f"/audit/trace/{job_id}")
    assert trace.status_code == 200
    payload = trace.json()
    assert payload["num_records"] >= 2
    names = {r["agent_name"] for r in payload["records"]}
    assert "__aggregate__" in names
