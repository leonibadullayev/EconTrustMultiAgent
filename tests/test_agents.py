"""Async tests for every agent (including the new SentimentAgent) plus the
trust-weighted voting aggregator and fault-isolation behaviour."""

from __future__ import annotations

from typing import List, Optional

import pytest

from agents import (
    AuditAgent,
    ForecastingAgent,
    MultimodalAgent,
    RetrievalAgent,
    SentimentAgent,
    build_enabled_agents,
)
from agents.base import AgentOutput, BaseAgent, ForecastContext
from coordination.trust_voting import TrustWeightedVoting
from data.synthetic_generator import MACRO_COLUMNS, generate_macro_dataset
from utils import naive_baseline


def make_context(target: str = "gdp_growth", text: Optional[List[str]] = None) -> ForecastContext:
    """Build a lightweight context (no chart files) for agent unit tests."""
    df = generate_macro_dataset(n_quarters=40, seed=7)
    series = {c: [float(x) for x in df[c]] for c in MACRO_COLUMNS}
    docs = text if text is not None else [
        "Growth has been resilient with robust expansion and easing financial conditions."
    ]
    return ForecastContext(
        target=target,
        horizon=1,
        series=series,
        dates=[str(d) for d in df["date"]],
        text_docs=docs,
        chart_paths=[],
        baseline=naive_baseline(series[target], 1),
    )


async def test_retrieval_agent_contract():
    out = await RetrievalAgent({"enabled": True, "top_k": 3}).safe_run(make_context())
    assert out.agent_name == "retrieval"
    assert out.prediction is not None
    assert 0.0 <= out.confidence <= 1.0
    assert len(out.evidence["retrieved_passages"]) == 3
    assert out.error is None


@pytest.mark.parametrize("fusion", ["cross_attention", "late_fusion"])
async def test_multimodal_agent_both_fusions(fusion: str):
    out = await MultimodalAgent({"enabled": True, "fusion": fusion, "embed_dim": 64}).safe_run(make_context())
    assert out.prediction is not None
    assert out.evidence["fusion_type"] == fusion
    assert 0.0 <= out.confidence <= 1.0


async def test_forecasting_agent_bvar():
    out = await ForecastingAgent({"enabled": True, "lags": 2}).safe_run(make_context())
    assert out.prediction is not None
    assert "bvar_point" in out.evidence
    assert out.evidence["in_sample_r2"] >= 0.0


async def test_sentiment_agent_sign_and_evidence():
    positive = make_context(text=["Strong robust growth, resilient recovery, optimistic upbeat expansion."])
    negative = make_context(text=["Severe recession, weak contraction, downturn, financial stress and shock, fragile."])
    pos = await SentimentAgent({"enabled": True, "delta_scale": 0.5}).safe_run(positive)
    neg = await SentimentAgent({"enabled": True, "delta_scale": 0.5}).safe_run(negative)

    assert pos.evidence["aggregate_sentiment"] > neg.evidence["aggregate_sentiment"]
    assert pos.prediction > neg.prediction  # positive tone lifts the forecast
    assert "per_document" in pos.evidence and len(pos.evidence["per_document"]) == 1
    assert -1.0 <= pos.evidence["aggregate_sentiment"] <= 1.0


async def test_audit_agent_is_passive():
    out = await AuditAgent({"enabled": True}).safe_run(make_context())
    assert out.prediction is None
    assert out.confidence == 1.0
    assert out.evidence["role"] == "passive_logger"


async def test_agent_failure_is_isolated():
    class Boom(BaseAgent):
        name = "boom"

        async def run(self, context: ForecastContext) -> AgentOutput:  # type: ignore[override]
            raise RuntimeError("explode")

    out = await Boom({"enabled": True}).safe_run(make_context())
    assert out.prediction is None
    assert out.confidence == 0.0
    assert out.error is not None and "explode" in out.error


def test_build_enabled_agents_respects_flags():
    cfg = {
        "retrieval": {"enabled": True},
        "multimodal": {"enabled": False},
        "forecasting": {"enabled": True},
        "sentiment": {"enabled": True},
        "audit": {"enabled": False},
    }
    names = {a.name for a in build_enabled_agents(cfg)}
    assert names == {"retrieval", "forecasting", "sentiment"}


def test_trust_weighted_voting_aggregate_and_update():
    voting = TrustWeightedVoting({"initial": 0.5, "learning_rate": 0.5})
    outputs = [
        AgentOutput("a", 2.0, 0.9, {}),
        AgentOutput("b", 3.0, 0.5, {}),
        AgentOutput("c", None, 1.0, {}),  # passive: ignored in voting
    ]
    agg = voting.aggregate(outputs)
    assert agg.num_voters == 2
    assert 2.0 <= agg.final_prediction <= 3.0
    assert 0.0 <= agg.meta_confidence <= 1.0

    voting.update(outputs, actual=2.0)  # 'a' was exactly right
    assert voting.trust_scores["a"] > voting.trust_scores["b"]
    assert len(voting.history) == 1
