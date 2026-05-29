"""Trust-weighted voting and online trust adaptation.

:class:`TrustWeightedVoting` maintains a scalar trust score per agent (initialised
to 0.5). It aggregates the agents' numeric predictions into a single forecast by
a trust- and confidence-weighted average, reports a *meta-confidence* that blends
inter-agent agreement with self-reported confidence, and updates trust online
from realised forecast error using a decaying learning rate.

Contribution C2: trust-weighted coordination with a transparent, reproducible
update rule whose entire trajectory is recorded for auditing/plotting.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Dict, Iterable, List, Optional

import numpy as np

from agents.base import AgentOutput
from utils import clamp


@dataclass
class AggregationResult:
    """Outcome of aggregating one round of agent outputs."""

    final_prediction: Optional[float]
    meta_confidence: float
    weights: Dict[str, float] = field(default_factory=dict)
    agreement: float = 0.0
    num_voters: int = 0
    contributions: List[Dict[str, Any]] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "final_prediction": self.final_prediction,
            "meta_confidence": self.meta_confidence,
            "weights": self.weights,
            "agreement": self.agreement,
            "num_voters": self.num_voters,
            "contributions": self.contributions,
        }


class TrustWeightedVoting:
    """Maintain per-agent trust and aggregate trust-weighted predictions."""

    def __init__(self, config: Optional[Dict[str, Any]] = None) -> None:
        cfg = config or {}
        self.initial: float = float(cfg.get("initial", 0.5))
        self.learning_rate: float = float(cfg.get("learning_rate", 0.25))
        self.decay: float = float(cfg.get("decay", 0.05))
        self.reward_scale: float = float(cfg.get("reward_scale", 1.0))
        self.min_trust: float = float(cfg.get("min_trust", 0.01))
        self.max_trust: float = float(cfg.get("max_trust", 0.99))

        self.trust_scores: Dict[str, float] = {}
        self.step: int = 0
        #: History snapshots for plotting: ``[{"step": int, "trust": {name: val}}]``.
        self.history: List[Dict[str, Any]] = []

    # -- registration ---------------------------------------------------------
    def register(self, name: str) -> None:
        """Ensure *name* has a trust entry (defaulting to the initial value)."""
        self.trust_scores.setdefault(name, self.initial)

    def register_many(self, names: Iterable[str]) -> None:
        for name in names:
            self.register(name)

    # -- aggregation ----------------------------------------------------------
    def aggregate(self, outputs: List[AgentOutput]) -> AggregationResult:
        """Trust- and confidence-weighted average of numeric predictions."""
        contributions: List[Dict[str, Any]] = []
        preds: List[float] = []
        raw_weights: List[float] = []
        names: List[str] = []

        for out in outputs:
            self.register(out.agent_name)
            if out.prediction is None or out.error is not None:
                continue
            pred = float(out.prediction)
            if math.isnan(pred) or math.isinf(pred):
                continue
            trust = self.trust_scores[out.agent_name]
            weight = max(trust, 0.0) * max(float(out.confidence), 0.0)
            preds.append(pred)
            raw_weights.append(weight)
            names.append(out.agent_name)

        if not preds:
            return AggregationResult(final_prediction=None, meta_confidence=0.0)

        weight_arr = np.asarray(raw_weights, dtype=float)
        if weight_arr.sum() <= 0:  # degenerate: fall back to equal weights
            weight_arr = np.ones_like(weight_arr)
        norm_weights = weight_arr / weight_arr.sum()

        pred_arr = np.asarray(preds, dtype=float)
        final = float(np.dot(norm_weights, pred_arr))

        # Meta-confidence blends agreement (low spread) with weighted confidence.
        spread = float(np.std(pred_arr))
        agreement = 1.0 / (1.0 + spread)
        weighted_conf = float(np.dot(norm_weights, weight_arr / np.maximum(
            np.asarray([self.trust_scores[n] for n in names]), 1e-9)))
        weighted_conf = clamp(weighted_conf, 0.0, 1.0)
        meta_conf = clamp(0.5 * agreement + 0.5 * weighted_conf, 0.0, 1.0)

        weights = {name: round(float(w), 4) for name, w in zip(names, norm_weights)}
        for name, pred, w in zip(names, preds, norm_weights):
            contributions.append(
                {
                    "agent": name,
                    "prediction": round(pred, 4),
                    "trust": round(self.trust_scores[name], 4),
                    "weight": round(float(w), 4),
                }
            )

        return AggregationResult(
            final_prediction=final,
            meta_confidence=meta_conf,
            weights=weights,
            agreement=round(agreement, 4),
            num_voters=len(preds),
            contributions=contributions,
        )

    # -- online update --------------------------------------------------------
    def update(self, outputs: List[AgentOutput], actual: float) -> Dict[str, float]:
        """Update trust from realised error and record a history snapshot.

        The reward for an agent is ``exp(-|error| / reward_scale) in (0, 1]`` and
        trust moves toward it with a decaying learning rate
        ``lr_t = learning_rate / (1 + decay * step)``.
        """
        lr_t = self.learning_rate / (1.0 + self.decay * self.step)
        for out in outputs:
            self.register(out.agent_name)
            if out.prediction is None or out.error is not None:
                continue
            pred = float(out.prediction)
            if math.isnan(pred) or math.isinf(pred):
                continue
            error = abs(pred - float(actual))
            reward = math.exp(-error / max(self.reward_scale, 1e-6))
            current = self.trust_scores[out.agent_name]
            updated = current + lr_t * (reward - current)
            self.trust_scores[out.agent_name] = clamp(updated, self.min_trust, self.max_trust)

        self.step += 1
        self.history.append({"step": self.step, "trust": dict(self.trust_scores)})
        return dict(self.trust_scores)

    def get_trust(self) -> Dict[str, float]:
        """Return a copy of the current trust scores."""
        return dict(self.trust_scores)

    def snapshot(self) -> None:
        """Record the current trust state without an update (e.g. step 0)."""
        self.history.append({"step": self.step, "trust": dict(self.trust_scores)})
