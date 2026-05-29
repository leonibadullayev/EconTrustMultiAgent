"""Sentiment agent (extensibility demonstration).

A custom agent added to show how cleanly the framework extends. It scores the
tone of the central-bank / IMF text with FinBERT (``ProsusAI/finbert``) when
HuggingFace models are enabled, otherwise with a deterministic finance lexicon.
The aggregate sentiment in ``[-1, 1]`` is turned into a small forecast
adjustment (``delta = delta_scale * sentiment``) over the shared baseline.

Contribution: demonstrates the pluggable :class:`BaseAgent` contract — a new
modality/signal becomes a first-class, trust-weighted, audited voter with no
changes to the orchestrator beyond a config flag.
"""

from __future__ import annotations

import re
from typing import Any, Dict, List, Sequence

import numpy as np

from agents.base import AgentOutput, BaseAgent, ForecastContext
from utils import clamp, hf_enabled

# Lexicon fallback (used when FinBERT is not enabled/available).
_POSITIVE = {
    "growth", "expansion", "strong", "robust", "recovery", "easing", "support",
    "improve", "improving", "resilient", "upbeat", "optimistic", "accelerate",
    "stimulus", "rebound", "gains", "solid", "confidence", "favourable",
}
_NEGATIVE = {
    "recession", "contraction", "weak", "slowdown", "downturn", "tightening",
    "restrictive", "hawkish", "risk", "risks", "stress", "decline", "falling",
    "pessimistic", "deteriorate", "shock", "fragile", "softening", "uncertainty",
}
_WORD_RE = re.compile(r"[a-z]+")


class SentimentAgent(BaseAgent):
    """Analyse text sentiment and emit a small numeric forecast adjustment."""

    name = "sentiment"

    def __init__(self, config: Dict[str, Any] | None = None, name: str | None = None) -> None:
        super().__init__(config, name)
        self.model_name = str(self.config.get("model", "ProsusAI/finbert"))
        self.delta_scale = float(self.config.get("delta_scale", 0.5))
        self._pipeline = None
        self._loaded = False

    def _load(self) -> None:
        if self._loaded:
            return
        self._loaded = True
        if not hf_enabled():
            return
        try:
            from transformers import pipeline

            self._pipeline = pipeline(
                "text-classification", model=self.model_name, top_k=None, truncation=True
            )
        except Exception:
            self._pipeline = None

    def _score_finbert(self, doc: str) -> tuple[float, float, str]:
        """Return ``(sentiment in [-1,1], model_confidence, label)`` via FinBERT."""
        scores = self._pipeline(doc[:512])[0]  # list of {label, score}
        probs = {item["label"].lower(): float(item["score"]) for item in scores}
        pos = probs.get("positive", 0.0)
        neg = probs.get("negative", 0.0)
        sentiment = pos - neg
        label = max(probs, key=probs.get)
        return sentiment, max(probs.values()), label

    def _score_lexicon(self, doc: str) -> tuple[float, float, str]:
        pos = neg = 0
        for tok in _WORD_RE.findall(doc.lower()):
            if tok in _POSITIVE:
                pos += 1
            elif tok in _NEGATIVE:
                neg += 1
        total = pos + neg
        if total == 0:
            return 0.0, 0.3, "neutral"
        sentiment = (pos - neg) / total
        label = "positive" if sentiment > 0 else "negative" if sentiment < 0 else "neutral"
        confidence = clamp(0.4 + 0.1 * total, 0.4, 0.9)
        return sentiment, confidence, label

    async def run(self, context: ForecastContext) -> AgentOutput:
        self._load()
        docs: Sequence[str] = context.text_docs or []
        per_doc: List[Dict[str, Any]] = []
        sentiments: List[float] = []
        confidences: List[float] = []

        for doc in docs:
            try:
                if self._pipeline is not None:
                    sentiment, conf, label = self._score_finbert(doc)
                    mode = "finbert"
                else:
                    sentiment, conf, label = self._score_lexicon(doc)
                    mode = "lexicon"
            except Exception:
                sentiment, conf, label = self._score_lexicon(doc)
                mode = "lexicon"
            sentiments.append(sentiment)
            confidences.append(conf)
            per_doc.append(
                {
                    "snippet": doc[:120] + ("..." if len(doc) > 120 else ""),
                    "sentiment": round(sentiment, 4),
                    "label": label,
                    "model_confidence": round(conf, 4),
                    "mode": mode,
                }
            )

        if sentiments:
            agg_sentiment = float(np.mean(sentiments))
            confidence = clamp(float(np.mean(confidences)), 0.1, 0.95)
        else:
            agg_sentiment, confidence = 0.0, 0.2

        delta = self.delta_scale * agg_sentiment
        prediction = context.baseline + delta

        evidence = {
            "aggregate_sentiment": round(agg_sentiment, 4),
            "delta_scale": self.delta_scale,
            "sentiment_delta": round(delta, 4),
            "baseline": round(context.baseline, 4),
            "num_docs": len(docs),
            "per_document": per_doc,
            "backend": "finbert" if self._pipeline is not None else "lexicon",
        }
        return AgentOutput(
            agent_name=self.name,
            prediction=float(prediction),
            confidence=float(confidence),
            evidence=evidence,
        )
