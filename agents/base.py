"""Core contracts shared by every agent.

This module defines three things:

* :class:`AgentOutput` — the uniform result every agent must return.
* :class:`ForecastContext` — the immutable bundle of multimodal inputs handed to
  each agent (time-series, central-bank text, chart image paths, plus a shared
  statistical ``baseline`` anchor).
* :class:`BaseAgent` — the abstract base class. Subclasses implement the async
  :meth:`BaseAgent.run`; the orchestrator always calls :meth:`BaseAgent.safe_run`,
  which adds timing and turns any exception into a well-formed failed
  :class:`AgentOutput` so one misbehaving agent never breaks the ensemble.
"""

from __future__ import annotations

import logging
import math
import time
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence

logger = logging.getLogger("econtrust.agents")


def _json_safe(value: Any) -> Any:
    """Coerce numpy/scalar values into plain JSON-serialisable Python types."""
    # Handle numpy scalars/arrays without importing numpy unconditionally.
    if hasattr(value, "item") and not isinstance(value, (str, bytes)):
        try:
            return value.item()
        except Exception:
            pass
    if hasattr(value, "tolist"):
        try:
            return value.tolist()
        except Exception:
            pass
    if isinstance(value, dict):
        return {str(k): _json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(v) for v in value]
    if isinstance(value, float) and (math.isnan(value) or math.isinf(value)):
        return None
    return value


@dataclass
class AgentOutput:
    """Uniform result returned by every agent.

    Attributes
    ----------
    agent_name:
        Identifier of the producing agent.
    prediction:
        Numeric point forecast on the scale of the target variable, or ``None``
        for agents (e.g. retrieval, audit) that contribute evidence but no number.
    confidence:
        Self-reported confidence in ``[0, 1]``.
    evidence:
        Arbitrary JSON-serialisable provenance used for auditing and the DAG.
    latency_ms:
        Wall-clock execution time, filled in by :meth:`BaseAgent.safe_run`.
    error:
        Populated only when the agent failed; ``None`` on success.
    """

    agent_name: str
    prediction: Optional[float]
    confidence: float
    evidence: Dict[str, Any] = field(default_factory=dict)
    latency_ms: float = 0.0
    error: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        """Return a JSON-serialisable representation (safe for DB/JSON columns)."""
        prediction = None
        if self.prediction is not None:
            pred = float(self.prediction)
            prediction = None if (math.isnan(pred) or math.isinf(pred)) else pred
        return {
            "agent_name": self.agent_name,
            "prediction": prediction,
            "confidence": float(self.confidence),
            "evidence": _json_safe(self.evidence),
            "latency_ms": float(self.latency_ms),
            "error": self.error,
        }


@dataclass
class ForecastContext:
    """Immutable multimodal input shared by all agents for a single job.

    Attributes
    ----------
    target:
        Name of the variable to forecast (e.g. ``"gdp_growth"``).
    horizon:
        Forecast horizon in quarters.
    series:
        Mapping of variable name -> ordered list of historical values.
    dates:
        ISO date strings aligned with the values in :attr:`series`.
    text_docs:
        Central-bank / IMF style text snippets.
    chart_paths:
        Filesystem paths to chart PNGs (consumed by the multimodal agent).
    baseline:
        Shared random-walk-with-drift anchor; agents refine this value.
    metadata:
        Free-form extra context (job id, generation parameters, ...).
    """

    target: str
    horizon: int = 1
    series: Dict[str, List[float]] = field(default_factory=dict)
    dates: List[str] = field(default_factory=list)
    text_docs: List[str] = field(default_factory=list)
    chart_paths: List[str] = field(default_factory=list)
    baseline: float = 0.0
    metadata: Dict[str, Any] = field(default_factory=dict)

    def target_series(self) -> List[float]:
        """Return the historical values for the target variable."""
        return [float(v) for v in self.series.get(self.target, [])]

    def feature_matrix(self) -> Dict[str, List[float]]:
        """Return all series except the target (exogenous features)."""
        return {k: v for k, v in self.series.items() if k != self.target}


class BaseAgent(ABC):
    """Abstract base class for all pluggable agents.

    Subclasses set the class attribute :attr:`name` and implement the async
    :meth:`run`. The orchestrator invokes :meth:`safe_run`, never :meth:`run`
    directly, guaranteeing fault isolation and consistent latency accounting.
    """

    #: Stable identifier used in trust scores, audit logs and the DAG.
    name: str = "base"

    def __init__(self, config: Optional[Dict[str, Any]] = None, name: Optional[str] = None) -> None:
        self.config: Dict[str, Any] = dict(config or {})
        if name is not None:
            self.name = name

    @property
    def enabled(self) -> bool:
        """Whether this agent should participate (driven by ``config.enabled``)."""
        return bool(self.config.get("enabled", True))

    @abstractmethod
    async def run(self, context: ForecastContext) -> AgentOutput:
        """Produce an :class:`AgentOutput` for *context*. Implemented by subclasses."""
        raise NotImplementedError

    async def safe_run(self, context: ForecastContext) -> AgentOutput:
        """Run the agent with timing and exception isolation.

        Any exception raised by :meth:`run` is caught and converted into a
        failed :class:`AgentOutput` (``prediction=None``, ``confidence=0``) so the
        orchestrator can continue with the remaining agents.
        """
        start = time.perf_counter()
        try:
            output = await self.run(context)
            output.latency_ms = (time.perf_counter() - start) * 1000.0
            return output
        except Exception as exc:  # noqa: BLE001 - deliberate broad fault isolation
            logger.exception("Agent '%s' failed: %s", self.name, exc)
            return AgentOutput(
                agent_name=self.name,
                prediction=None,
                confidence=0.0,
                evidence={"error": str(exc), "error_type": type(exc).__name__},
                latency_ms=(time.perf_counter() - start) * 1000.0,
                error=str(exc),
            )

    # -- small shared helpers -------------------------------------------------
    @staticmethod
    def _bounded_delta(raw: float, scale: float) -> float:
        """Squash an unbounded signal into ``(-scale, +scale)`` via ``tanh``."""
        return float(scale * math.tanh(raw))

    @staticmethod
    def _mean(values: Sequence[float]) -> float:
        vals = [float(v) for v in values]
        return sum(vals) / len(vals) if vals else 0.0
