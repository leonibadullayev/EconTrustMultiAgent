"""Pluggable agent package.

Every agent subclasses :class:`~agents.base.BaseAgent` and is registered in
:data:`AGENT_REGISTRY`. :func:`build_enabled_agents` reads the ``agents`` section
of the configuration and instantiates exactly those marked ``enabled: true`` —
the single extension point new agents (like :class:`SentimentAgent`) plug into.
"""

from __future__ import annotations

from typing import Any, Dict, List, Type

from agents.audit_agent import AuditAgent
from agents.base import AgentOutput, BaseAgent, ForecastContext
from agents.forecasting_agent import ForecastingAgent
from agents.multimodal_agent import MultimodalAgent
from agents.retrieval_agent import RetrievalAgent
from agents.sentiment_agent import SentimentAgent

# Ordered so the audit observer is always last.
_AGENT_CLASSES: List[Type[BaseAgent]] = [
    RetrievalAgent,
    MultimodalAgent,
    ForecastingAgent,
    SentimentAgent,
    AuditAgent,
]

#: Mapping of agent name -> class, used to build agents from config.
AGENT_REGISTRY: Dict[str, Type[BaseAgent]] = {cls.name: cls for cls in _AGENT_CLASSES}


def build_enabled_agents(agents_config: Dict[str, Any]) -> List[BaseAgent]:
    """Instantiate every agent whose config block has ``enabled: true``.

    Parameters
    ----------
    agents_config:
        The ``agents`` section of the loaded configuration.

    Returns
    -------
    list of BaseAgent
        Instantiated, enabled agents in registry order.
    """
    agents: List[BaseAgent] = []
    for name, cls in AGENT_REGISTRY.items():
        block = agents_config.get(name, {}) or {}
        if block.get("enabled", False):
            agents.append(cls(config=block))
    return agents


__all__ = [
    "AgentOutput",
    "BaseAgent",
    "ForecastContext",
    "RetrievalAgent",
    "MultimodalAgent",
    "ForecastingAgent",
    "SentimentAgent",
    "AuditAgent",
    "AGENT_REGISTRY",
    "build_enabled_agents",
]
