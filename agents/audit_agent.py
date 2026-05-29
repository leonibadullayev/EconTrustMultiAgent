"""Passive audit agent.

This agent makes no prediction. It participates in the orchestration purely to
mark, in the provenance trail itself, that an auditing role observed the round —
a small but meaningful element of EU-AI-Act-style accountability (the audit step
is a first-class, logged participant rather than an out-of-band side effect).

Contribution C2: end-to-end auditability.
"""

from __future__ import annotations

import datetime as _dt
from typing import Any, Dict

from agents.base import AgentOutput, BaseAgent, ForecastContext


class AuditAgent(BaseAgent):
    """A non-predicting agent that records observation metadata."""

    name = "audit"

    async def run(self, context: ForecastContext) -> AgentOutput:
        evidence: Dict[str, Any] = {
            "role": "passive_logger",
            "observed_target": context.target,
            "horizon": context.horizon,
            "num_text_docs": len(context.text_docs),
            "num_charts": len(context.chart_paths),
            "series_length": len(context.target_series()),
            "observed_at": _dt.datetime.now(_dt.timezone.utc).isoformat(),
            "note": "Provenance observer; contributes no numeric vote.",
        }
        return AgentOutput(
            agent_name=self.name,
            prediction=None,            # passive: never votes
            confidence=1.0,             # fully confident in its (non-)claim
            evidence=evidence,
        )
