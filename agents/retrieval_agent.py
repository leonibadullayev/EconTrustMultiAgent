"""GraphRAG-style retrieval agent.

Retrieves evidence from a small, synthetic-but-realistic *economic knowledge
graph* whose nodes are causal statements (each annotated with a directional
effect on the target variable) and whose edges encode economic relations. A
query describing current conditions is embedded with a sentence-transformer
(falling back to deterministic hashed bag-of-words when the model is
unavailable), matched against the nodes, and the retrieved nodes' effects are
aggregated into a numeric forecast adjustment over the shared baseline.

Contribution C1/C4: grounded, explainable retrieval with an auditable subgraph.
"""

from __future__ import annotations

import hashlib
import re
from typing import Any, Dict, List, Sequence

import numpy as np

from agents.base import AgentOutput, BaseAgent, ForecastContext
from utils import clamp, hf_enabled, softmax

_TOKEN_RE = re.compile(r"[a-z]+")


def _tokenize(text: str) -> List[str]:
    return _TOKEN_RE.findall(text.lower())


def _hash_embed(text: str, dim: int = 256) -> np.ndarray:
    """Deterministic signed hashed bag-of-words embedding (process-independent)."""
    vec = np.zeros(dim, dtype=np.float32)
    for tok in _tokenize(text):
        digest = int(hashlib.md5(tok.encode("utf-8")).hexdigest(), 16)
        idx = digest % dim
        sign = 1.0 if (digest >> 8) % 2 == 0 else -1.0
        vec[idx] += sign
    norm = float(np.linalg.norm(vec))
    return vec / norm if norm > 0 else vec


def build_economic_knowledge_graph(target: str) -> Dict[str, Any]:
    """Return a synthetic knowledge graph keyed to *target*.

    Each node carries a textual ``passage`` and a ``delta``: the typical
    direction/magnitude (in target units) the described condition implies for the
    next-quarter value. Edges encode economic relations between concepts.
    """
    # Direction multiplier: for unemployment, "good news" lowers the number.
    s = -1.0 if target == "unemployment" else 1.0
    nodes: List[Dict[str, Any]] = [
        {"id": "hawkish_policy", "topic": "monetary_policy",
         "passage": "FOMC minutes signalling a restrictive, hawkish policy stance "
                    "with rate hikes historically precede slower demand.",
         "delta": -0.45 * s},
        {"id": "dovish_policy", "topic": "monetary_policy",
         "passage": "Dovish central bank guidance and rate cuts ease financial "
                    "conditions and tend to support stronger activity.",
         "delta": 0.40 * s},
        {"id": "rising_pmi", "topic": "business_cycle",
         "passage": "Rising purchasing managers' indices and new orders point to "
                    "an expansion in output over the coming quarters.",
         "delta": 0.35 * s},
        {"id": "falling_pmi", "topic": "business_cycle",
         "passage": "Contracting PMI and weak industrial production are classic "
                    "leading indicators of a downturn.",
         "delta": -0.38 * s},
        {"id": "tight_labor", "topic": "labor_market",
         "passage": "A tight labour market with low unemployment supports household "
                    "consumption and resilient growth.",
         "delta": 0.25 * s},
        {"id": "rising_claims", "topic": "labor_market",
         "passage": "Rising initial jobless claims indicate a cooling labour market "
                    "and softening momentum.",
         "delta": -0.30 * s},
        {"id": "inflation_surprise", "topic": "prices",
         "passage": "Persistent upside inflation surprises raise the odds of further "
                    "tightening and weigh on the real economy.",
         "delta": -0.28 * s},
        {"id": "disinflation", "topic": "prices",
         "passage": "A credible disinflation path restores real incomes and supports "
                    "a soft landing scenario.",
         "delta": 0.22 * s},
        {"id": "credit_easing", "topic": "financial_conditions",
         "passage": "Easing credit spreads and buoyant equity markets loosen "
                    "financial conditions and lift investment.",
         "delta": 0.30 * s},
        {"id": "credit_stress", "topic": "financial_conditions",
         "passage": "Widening credit spreads and banking stress tighten financial "
                    "conditions and depress lending.",
         "delta": -0.42 * s},
        {"id": "fiscal_stimulus", "topic": "fiscal",
         "passage": "Sizable fiscal stimulus and infrastructure spending provide a "
                    "near-term boost to aggregate demand.",
         "delta": 0.33 * s},
        {"id": "external_shock", "topic": "external",
         "passage": "Adverse external shocks such as an energy price spike sap real "
                    "incomes and dampen the outlook.",
         "delta": -0.35 * s},
    ]
    edges = [
        {"source": "hawkish_policy", "relation": "tightens", "target": "credit_stress"},
        {"source": "dovish_policy", "relation": "loosens", "target": "credit_easing"},
        {"source": "rising_pmi", "relation": "lifts", "target": "tight_labor"},
        {"source": "falling_pmi", "relation": "raises", "target": "rising_claims"},
        {"source": "inflation_surprise", "relation": "triggers", "target": "hawkish_policy"},
        {"source": "disinflation", "relation": "enables", "target": "dovish_policy"},
        {"source": "external_shock", "relation": "drives", "target": "inflation_surprise"},
        {"source": "credit_stress", "relation": "amplifies", "target": "falling_pmi"},
    ]
    return {"nodes": nodes, "edges": edges, "target": target}


class RetrievalAgent(BaseAgent):
    """Retrieve and aggregate causal evidence for the target variable."""

    name = "retrieval"

    def __init__(self, config: Dict[str, Any] | None = None, name: str | None = None) -> None:
        super().__init__(config, name)
        self.top_k = int(self.config.get("top_k", 4))
        self.model_name = str(self.config.get("model", "sentence-transformers/all-MiniLM-L6-v2"))
        self._encoder = None
        self._mode = "lexical"
        self._loaded = False

    def _load_encoder(self) -> None:
        if self._loaded:
            return
        self._loaded = True
        if not hf_enabled():  # deterministic fallback by default
            self._mode = "lexical"
            return
        try:  # sentence-transformers is optional / heavy
            from sentence_transformers import SentenceTransformer

            self._encoder = SentenceTransformer(self.model_name)
            self._mode = "sentence-transformer"
        except Exception:
            self._encoder = None
            self._mode = "lexical"

    def _encode(self, texts: Sequence[str]) -> np.ndarray:
        """Return an ``(n, d)`` matrix of (roughly) unit-norm embeddings."""
        self._load_encoder()
        if self._encoder is not None:
            try:
                emb = self._encoder.encode(list(texts), normalize_embeddings=True)
                return np.asarray(emb, dtype=np.float32)
            except Exception:
                self._mode = "lexical"
        return np.stack([_hash_embed(t) for t in texts])

    def _build_query(self, context: ForecastContext) -> str:
        series = context.target_series()
        recent = series[-4:] if series else []
        trend = "stable"
        if len(recent) >= 2:
            trend = "rising" if recent[-1] >= recent[0] else "falling"
        latest = f"{recent[-1]:.2f}" if recent else "unknown"
        docs = " ".join(context.text_docs[:3])
        return (
            f"Current {context.target.replace('_', ' ')} is {latest} and {trend}. "
            f"Outlook context: {docs}"
        )

    async def run(self, context: ForecastContext) -> AgentOutput:
        graph = context.metadata.get("knowledge_graph") or build_economic_knowledge_graph(
            context.target
        )
        nodes: List[Dict[str, Any]] = graph["nodes"]
        passages = [n["passage"] for n in nodes]

        query = self._build_query(context)
        query_emb = self._encode([query])[0]
        node_embs = self._encode(passages)

        sims = node_embs @ query_emb  # cosine (embeddings are ~unit-norm)
        order = np.argsort(-sims)[: self.top_k]
        weights = softmax([sims[i] * 5.0 for i in order])  # temperature-sharpened

        retrieved: List[Dict[str, Any]] = []
        weighted_delta = 0.0
        for w, i in zip(weights, order):
            node = nodes[int(i)]
            weighted_delta += w * float(node["delta"])
            retrieved.append(
                {
                    "id": node["id"],
                    "topic": node["topic"],
                    "passage": node["passage"],
                    "similarity": round(float(sims[int(i)]), 4),
                    "weight": round(float(w), 4),
                    "implied_delta": float(node["delta"]),
                }
            )

        retrieved_ids = {r["id"] for r in retrieved}
        subgraph_edges = [
            e for e in graph["edges"]
            if e["source"] in retrieved_ids or e["target"] in retrieved_ids
        ]

        prediction = context.baseline + weighted_delta
        mean_sim = float(np.mean([sims[int(i)] for i in order]))
        confidence = clamp(0.5 + 0.5 * mean_sim, 0.05, 0.95)

        evidence = {
            "mode": self._mode,
            "query": query,
            "top_k": self.top_k,
            "retrieved_passages": retrieved,
            "subgraph_edges": subgraph_edges,
            "baseline": round(context.baseline, 4),
            "aggregated_delta": round(weighted_delta, 4),
        }
        return AgentOutput(
            agent_name=self.name,
            prediction=float(prediction),
            confidence=float(confidence),
            evidence=evidence,
        )
