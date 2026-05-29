"""Pydantic request/response schemas for the API."""

from __future__ import annotations

from typing import Any, Dict, List, Optional

from pydantic import BaseModel, Field


class ForecastRequest(BaseModel):
    """Body for ``POST /forecast``. All fields default to ``config.yaml``."""

    target: Optional[str] = Field(
        default=None, description="gdp_growth | inflation | unemployment"
    )
    horizon: Optional[int] = Field(default=None, ge=1, le=12, description="Quarters ahead")
    history_quarters: Optional[int] = Field(default=None, ge=16, le=400)
    seed: Optional[int] = Field(default=None, description="Reproducibility seed")

    model_config = {
        "json_schema_extra": {
            "example": {"target": "gdp_growth", "horizon": 1, "history_quarters": 80, "seed": 42}
        }
    }


class ForecastSubmitResponse(BaseModel):
    """Response to a forecast submission."""

    job_id: str
    status: str
    mode: str = Field(description="celery | inline")
    message: str


class JobStatusResponse(BaseModel):
    """Lifecycle + result for a job."""

    job_id: str
    status: str
    target: Optional[str] = None
    horizon: Optional[int] = None
    result: Optional[Dict[str, Any]] = None
    error: Optional[str] = None


class AuditTraceResponse(BaseModel):
    """Full provenance trace for a job."""

    job_id: str
    num_records: int
    records: List[Dict[str, Any]]


class HealthResponse(BaseModel):
    """Service health and capability report."""

    status: str
    version: str
    enabled_agents: List[str]
    database: str
    database_connected: bool
    celery_configured: bool
    fusion_backend: str
