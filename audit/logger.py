"""Audit logger: persistence layer over the SQLAlchemy models.

:class:`AuditLogger` owns the engine/session factory and exposes small,
thread-safe methods used by the orchestrator, the Celery worker and the API. It
defaults to a local SQLite file and transparently switches to PostgreSQL when
``DATABASE_URL`` (via ``config.yaml``) points there.
"""

from __future__ import annotations

import logging
from typing import Any, Dict, List, Optional

from sqlalchemy import create_engine, select
from sqlalchemy.engine import Engine
from sqlalchemy.orm import Session, sessionmaker

from agents.base import AgentOutput
from audit.models import AuditRecord, Base, ForecastJob
from config_loader import get_config

logger = logging.getLogger("econtrust.audit")


class AuditLogger:
    """Create/query audit records and forecast-job rows."""

    def __init__(self, database_url: Optional[str] = None, create: bool = True) -> None:
        self.database_url = database_url or get_config().get(
            "database.url", "sqlite:///./econtrust_audit.db"
        )
        self.engine: Engine = self._make_engine(self.database_url)
        self._Session = sessionmaker(bind=self.engine, expire_on_commit=False)
        if create:
            self.create_all()

    @staticmethod
    def _make_engine(url: str) -> Engine:
        kwargs: Dict[str, Any] = {"future": True}
        if url.startswith("sqlite"):
            # Allow cross-thread use (FastAPI + worker share a file DB locally).
            kwargs["connect_args"] = {"check_same_thread": False}
        return create_engine(url, **kwargs)

    def create_all(self) -> None:
        """Create tables if they do not already exist."""
        Base.metadata.create_all(self.engine)

    # -- writes ---------------------------------------------------------------
    def log(
        self,
        job_id: str,
        agent_name: str,
        prediction: Optional[float],
        confidence: float,
        evidence: Optional[Dict[str, Any]] = None,
        error: Optional[str] = None,
        latency_ms: float = 0.0,
    ) -> None:
        """Insert a single :class:`AuditRecord`."""
        with self._Session() as session:  # type: Session
            session.add(
                AuditRecord(
                    job_id=job_id,
                    agent_name=agent_name,
                    prediction=prediction,
                    confidence=float(confidence),
                    evidence=evidence or {},
                    error=error,
                    latency_ms=float(latency_ms),
                )
            )
            session.commit()

    def log_output(self, job_id: str, output: AgentOutput) -> None:
        """Convenience wrapper to log an :class:`AgentOutput`."""
        self.log(
            job_id=job_id,
            agent_name=output.agent_name,
            prediction=output.prediction,
            confidence=output.confidence,
            evidence=output.evidence,
            error=output.error,
            latency_ms=output.latency_ms,
        )

    # -- job lifecycle --------------------------------------------------------
    def create_job(self, job_id: str, target: str, horizon: int) -> None:
        with self._Session() as session:
            session.merge(ForecastJob(job_id=job_id, target=target, horizon=horizon, status="PENDING"))
            session.commit()

    def update_job(
        self,
        job_id: str,
        status: str,
        result: Optional[Dict[str, Any]] = None,
        error: Optional[str] = None,
    ) -> None:
        with self._Session() as session:
            job = session.get(ForecastJob, job_id)
            if job is None:
                job = ForecastJob(job_id=job_id, target="", horizon=1)
                session.add(job)
            job.status = status
            if result is not None:
                job.result = result
            if error is not None:
                job.error = error
            session.commit()

    def get_job(self, job_id: str) -> Optional[Dict[str, Any]]:
        with self._Session() as session:
            job = session.get(ForecastJob, job_id)
            return job.to_dict() if job else None

    # -- reads ----------------------------------------------------------------
    def get_trace(self, job_id: str) -> List[Dict[str, Any]]:
        """Return all audit records for *job_id*, ordered chronologically."""
        with self._Session() as session:
            stmt = (
                select(AuditRecord)
                .where(AuditRecord.job_id == job_id)
                .order_by(AuditRecord.id.asc())
            )
            return [row.to_dict() for row in session.scalars(stmt).all()]

    def recent_job_ids(self, limit: int = 20) -> List[str]:
        """Return the most recent distinct job ids (newest first)."""
        with self._Session() as session:
            stmt = select(ForecastJob).order_by(ForecastJob.created_at.desc()).limit(limit)
            return [job.job_id for job in session.scalars(stmt).all()]
