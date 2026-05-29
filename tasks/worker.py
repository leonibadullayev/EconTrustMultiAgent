"""Celery worker and the shared job-execution function.

:func:`execute_forecast_job` is the single source of truth for running a forecast
job end-to-end (generate data -> build context -> orchestrate -> persist result).
It is importable without Celery, so the API can run it inline via
``BackgroundTasks`` when no broker is available. When Celery *is* installed, the
same function is wrapped as the ``run_forecast_task`` task.
"""

from __future__ import annotations

import logging
from typing import Any, Dict, Optional

from audit import AuditLogger
from config_loader import get_config
from coordination import Orchestrator
from data import generate_all

logger = logging.getLogger("econtrust.worker")


def execute_forecast_job(job_id: str, request: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """Run a complete forecast job and persist its result + audit trail.

    Parameters
    ----------
    job_id:
        Identifier created by the API (also used to key the audit records).
    request:
        Optional overrides: ``target``, ``horizon``, ``history_quarters``, ``seed``.

    Returns
    -------
    dict
        The serialised :class:`~coordination.orchestrator.ForecastResult`.
    """
    request = request or {}
    cfg = get_config()
    target = request.get("target") or cfg.get("forecast.target", "gdp_growth")
    horizon = int(request.get("horizon") or cfg.get("forecast.horizon", 1))
    n_quarters = int(request.get("history_quarters") or cfg.get("forecast.history_quarters", 80))
    seed = int(request["seed"]) if request.get("seed") is not None else int(cfg.get("project.seed", 42))

    audit = AuditLogger()
    audit.create_job(job_id, target=target, horizon=horizon)
    audit.update_job(job_id, status="RUNNING")
    try:
        dataset = generate_all(
            target=target,
            n_quarters=n_quarters,
            seed=seed,
            charts_dir=cfg.get("paths.generated_charts", "generated_charts"),
        )
        context = dataset.to_forecast_context(target=target, horizon=horizon)
        orchestrator = Orchestrator(cfg, audit_logger=audit)
        result = orchestrator.forecast_sync(context, job_id=job_id)
        audit.update_job(job_id, status="COMPLETED", result=result.to_dict())
        return result.to_dict()
    except Exception as exc:  # noqa: BLE001
        logger.exception("Forecast job %s failed", job_id)
        audit.update_job(job_id, status="FAILED", error=str(exc))
        raise


# --- Celery wiring (optional) ------------------------------------------------
try:
    from celery import Celery

    CELERY_AVAILABLE = True
except Exception:  # pragma: no cover - celery absent on minimal installs
    CELERY_AVAILABLE = False

celery_app = None
run_forecast_task = None

if CELERY_AVAILABLE:
    _cfg = get_config()
    celery_app = Celery(
        "econtrust",
        broker=_cfg.get("celery.broker_url", "redis://localhost:6379/0"),
        backend=_cfg.get("celery.result_backend", "redis://localhost:6379/1"),
    )
    celery_app.conf.update(
        task_serializer="json",
        result_serializer="json",
        accept_content=["json"],
        task_track_started=True,
        broker_connection_retry_on_startup=True,
    )

    @celery_app.task(name="econtrust.run_forecast_task")
    def run_forecast_task(job_id: str, request: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:  # type: ignore[misc]
        """Celery entry point delegating to :func:`execute_forecast_job`."""
        return execute_forecast_job(job_id, request)
