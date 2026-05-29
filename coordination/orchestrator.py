"""Agent orchestration.

The :class:`Orchestrator` runs every enabled agent **concurrently**
(``asyncio.gather``), isolates per-agent failures, logs each output plus the
final aggregate to the audit trail, aggregates via
:class:`~coordination.trust_voting.TrustWeightedVoting`, and returns a single
:class:`ForecastResult`. It optionally performs an online trust update when the
realised value is supplied (used by the historical trust-evolution simulation).
"""

from __future__ import annotations

import asyncio
import datetime as _dt
import logging
import uuid
from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List, Optional

from agents import build_enabled_agents
from agents.base import AgentOutput, BaseAgent, ForecastContext
from config_loader import Config
from coordination.trust_voting import AggregationResult, TrustWeightedVoting

logger = logging.getLogger("econtrust.orchestrator")


@dataclass
class ForecastResult:
    """Final, audit-ready result of a forecasting job."""

    job_id: str
    target: str
    horizon: int
    baseline: float
    final_prediction: Optional[float]
    meta_confidence: float
    agreement: float
    num_voters: int
    weights: Dict[str, float] = field(default_factory=dict)
    trust_scores: Dict[str, float] = field(default_factory=dict)
    contributions: List[Dict[str, Any]] = field(default_factory=list)
    agent_outputs: List[Dict[str, Any]] = field(default_factory=list)
    created_at: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


class Orchestrator:
    """Coordinates agents, trust voting and audit logging for a forecast job."""

    def __init__(
        self,
        config: Config,
        audit_logger: Optional[Any] = None,
        agents: Optional[List[BaseAgent]] = None,
        voting: Optional[TrustWeightedVoting] = None,
    ) -> None:
        self.config = config
        self.audit_logger = audit_logger
        self.agents: List[BaseAgent] = (
            agents if agents is not None else build_enabled_agents(config.section("agents"))
        )
        self.voting: TrustWeightedVoting = voting or TrustWeightedVoting(config.section("trust"))
        self.voting.register_many([a.name for a in self.agents])

    # -- logging helpers (never raise) ---------------------------------------
    def _safe_log_output(self, job_id: str, output: AgentOutput) -> None:
        if self.audit_logger is None:
            return
        try:
            self.audit_logger.log_output(job_id, output)
        except Exception as exc:  # noqa: BLE001
            logger.warning("Audit logging failed for %s: %s", output.agent_name, exc)

    def _safe_log_aggregate(self, job_id: str, agg: AggregationResult) -> None:
        if self.audit_logger is None:
            return
        try:
            self.audit_logger.log(
                job_id=job_id,
                agent_name="__aggregate__",
                prediction=agg.final_prediction,
                confidence=agg.meta_confidence,
                evidence=agg.to_dict(),
            )
        except Exception as exc:  # noqa: BLE001
            logger.warning("Audit logging failed for aggregate: %s", exc)

    # -- core -----------------------------------------------------------------
    async def forecast(
        self,
        context: ForecastContext,
        job_id: Optional[str] = None,
        actual: Optional[float] = None,
    ) -> ForecastResult:
        """Run all enabled agents concurrently and aggregate their outputs."""
        job_id = job_id or uuid.uuid4().hex
        if not self.agents:
            raise RuntimeError("No agents enabled; check the 'agents' config section.")

        outputs: List[AgentOutput] = await asyncio.gather(
            *(agent.safe_run(context) for agent in self.agents)
        )

        for output in outputs:
            self._safe_log_output(job_id, output)

        aggregation = self.voting.aggregate(outputs)
        self._safe_log_aggregate(job_id, aggregation)

        if actual is not None:
            self.voting.update(outputs, actual)

        return ForecastResult(
            job_id=job_id,
            target=context.target,
            horizon=context.horizon,
            baseline=round(float(context.baseline), 4),
            final_prediction=aggregation.final_prediction,
            meta_confidence=aggregation.meta_confidence,
            agreement=aggregation.agreement,
            num_voters=aggregation.num_voters,
            weights=aggregation.weights,
            trust_scores=self.voting.get_trust(),
            contributions=aggregation.contributions,
            agent_outputs=[o.to_dict() for o in outputs],
            created_at=_dt.datetime.now(_dt.timezone.utc).isoformat(),
        )

    def forecast_sync(
        self,
        context: ForecastContext,
        job_id: Optional[str] = None,
        actual: Optional[float] = None,
    ) -> ForecastResult:
        """Synchronous wrapper around :meth:`forecast` for non-async callers."""
        return asyncio.run(self.forecast(context, job_id=job_id, actual=actual))
