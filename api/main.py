"""FastAPI application exposing the forecasting service.

Endpoints
---------
* ``POST /forecast`` — submit an async forecast job (Celery when a broker is
  reachable, otherwise an in-process background task).
* ``GET  /job/{id}/status`` — poll job lifecycle and final result.
* ``GET  /audit/trace/{id}`` — retrieve the full provenance trace.
* ``GET  /health`` — service + capability report.
"""

from __future__ import annotations

import logging
import os
import uuid
from typing import Any, Dict

from fastapi import BackgroundTasks, FastAPI, HTTPException
from sqlalchemy import text

from agents import build_enabled_agents
from api.models import (
    AuditTraceResponse,
    ForecastRequest,
    ForecastSubmitResponse,
    HealthResponse,
    JobStatusResponse,
)
from audit import AuditLogger
from config_loader import get_config
from fusion.factory import TORCH_AVAILABLE
from tasks.worker import execute_forecast_job, run_forecast_task

logger = logging.getLogger("econtrust.api")

app = FastAPI(
    title="EconTrustMultiAgent",
    description="Trustworthy multi-agent economic forecasting with auditable, "
    "trust-weighted coordination and privacy-aware learning.",
    version=str(get_config().get("project.version", "0.1.0")),
)

# Single shared audit logger / config for the process.
_config = get_config()
_audit = AuditLogger()


def _force_inline() -> bool:
    """Force in-process execution (used by tests and broker-less environments)."""
    return os.environ.get("ECONTRUST_FORCE_INLINE", "0").strip().lower() in {"1", "true", "yes"}


@app.get("/health", response_model=HealthResponse)
def health() -> HealthResponse:
    """Report service health and capabilities."""
    db_connected = True
    try:
        with _audit.engine.connect() as conn:
            conn.execute(text("SELECT 1"))
    except Exception:  # noqa: BLE001
        db_connected = False

    enabled = [a.name for a in build_enabled_agents(_config.section("agents"))]
    return HealthResponse(
        status="ok",
        version=str(_config.get("project.version", "0.1.0")),
        enabled_agents=enabled,
        database=_audit.database_url.split("://", 1)[0],
        database_connected=db_connected,
        celery_configured=run_forecast_task is not None,
        fusion_backend="torch" if TORCH_AVAILABLE else "numpy",
    )


@app.post("/forecast", response_model=ForecastSubmitResponse, status_code=202)
def submit_forecast(request: ForecastRequest, background_tasks: BackgroundTasks) -> ForecastSubmitResponse:
    """Submit an asynchronous forecast job and return its id immediately."""
    job_id = uuid.uuid4().hex
    target = request.target or _config.get("forecast.target", "gdp_growth")
    horizon = int(request.horizon or _config.get("forecast.horizon", 1))
    _audit.create_job(job_id, target=target, horizon=horizon)
    payload: Dict[str, Any] = request.model_dump()

    # Prefer Celery; fall back to an in-process background task.
    if run_forecast_task is not None and not _force_inline():
        try:
            run_forecast_task.delay(job_id, payload)
            return ForecastSubmitResponse(
                job_id=job_id, status="PENDING", mode="celery",
                message="Job queued on Celery. Poll /job/{id}/status.",
            )
        except Exception as exc:  # noqa: BLE001 - broker unreachable -> inline
            logger.warning("Celery enqueue failed (%s); running inline.", exc)

    background_tasks.add_task(execute_forecast_job, job_id, payload)
    return ForecastSubmitResponse(
        job_id=job_id, status="PENDING", mode="inline",
        message="Job running in-process. Poll /job/{id}/status.",
    )


@app.get("/job/{job_id}/status", response_model=JobStatusResponse)
def job_status(job_id: str) -> JobStatusResponse:
    """Return the lifecycle status (and result, when finished) of a job."""
    job = _audit.get_job(job_id)
    if job is None:
        raise HTTPException(status_code=404, detail=f"Unknown job_id: {job_id}")
    return JobStatusResponse(
        job_id=job["job_id"],
        status=job["status"],
        target=job.get("target"),
        horizon=job.get("horizon"),
        result=job.get("result"),
        error=job.get("error"),
    )


@app.get("/audit/trace/{job_id}", response_model=AuditTraceResponse)
def audit_trace(job_id: str) -> AuditTraceResponse:
    """Return the full provenance trace (one record per agent + aggregate)."""
    records = _audit.get_trace(job_id)
    if not records:
        raise HTTPException(status_code=404, detail=f"No audit records for job_id: {job_id}")
    return AuditTraceResponse(job_id=job_id, num_records=len(records), records=records)
