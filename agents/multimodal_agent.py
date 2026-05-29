"""Multimodal grounding agent.

Fuses three modalities into a single forecast adjustment:

* **text** — central-bank / IMF snippets, encoded with DistilBERT (mean-pooled)
  or a deterministic hashed bag-of-words fallback.
* **time-series** — a patch embedding of the recent target history.
* **chart image** — a CLIP image embedding of the generated chart PNG, or simple
  pixel statistics when CLIP/PIL are unavailable.

The per-modality embeddings are combined by the configured fusion module
(``cross_attention`` or ``late_fusion``). The fused representation, together with
interpretable per-modality signals (momentum, text tone, chart trend), yields a
bounded adjustment over the shared baseline.

Contribution C1: joint reasoning over time-series, text and chart images.
"""

from __future__ import annotations

import re
from functools import lru_cache
from typing import Any, Dict, List, Optional, Sequence

import numpy as np

from agents.base import AgentOutput, BaseAgent, ForecastContext
from fusion.factory import build_fusion
from utils import clamp, hf_enabled

# Small finance lexicon for the deterministic text-tone fallback.
_POSITIVE = {
    "growth", "expansion", "strong", "robust", "recovery", "easing", "support",
    "improve", "improving", "resilient", "upbeat", "optimistic", "accelerate",
    "stimulus", "rebound", "gains", "solid",
}
_NEGATIVE = {
    "recession", "contraction", "weak", "slowdown", "downturn", "tightening",
    "restrictive", "hawkish", "risk", "risks", "stress", "decline", "falling",
    "pessimistic", "deteriorate", "shock", "fragile", "softening",
}
_WORD_RE = re.compile(r"[a-z]+")


@lru_cache(maxsize=32)
def _seeded_projection(in_dim: int, out_dim: int) -> np.ndarray:
    """Return a fixed (seeded) random projection matrix ``(in_dim, out_dim)``."""
    rng = np.random.default_rng(2024)
    scale = 1.0 / np.sqrt(max(in_dim, 1))
    return rng.normal(0.0, scale, size=(in_dim, out_dim)).astype(np.float32)


def _project(vec: np.ndarray, out_dim: int) -> np.ndarray:
    vec = np.asarray(vec, dtype=np.float32).ravel()
    if vec.size == 0:
        return np.zeros(out_dim, dtype=np.float32)
    return vec @ _seeded_projection(vec.size, out_dim)


def _lexical_tone(docs: Sequence[str]) -> float:
    pos = neg = 0
    for doc in docs:
        for tok in _WORD_RE.findall(doc.lower()):
            if tok in _POSITIVE:
                pos += 1
            elif tok in _NEGATIVE:
                neg += 1
    total = pos + neg
    return 0.0 if total == 0 else (pos - neg) / total


class MultimodalAgent(BaseAgent):
    """Cross-modal forecaster combining text, time-series and chart signals."""

    name = "multimodal"

    def __init__(self, config: Dict[str, Any] | None = None, name: str | None = None) -> None:
        super().__init__(config, name)
        self.embed_dim = int(self.config.get("embed_dim", 128))
        self.fusion_kind = str(self.config.get("fusion", "cross_attention"))
        self.text_model_name = str(self.config.get("text_model", "distilbert-base-uncased"))
        self.clip_model_name = str(self.config.get("clip_model", "openai/clip-vit-base-patch32"))
        self._fusion = build_fusion(
            {
                "type": self.fusion_kind,
                "embed_dim": self.embed_dim,
                "num_heads": int(self.config.get("num_heads", 4)),
                "dropout": float(self.config.get("dropout", 0.1)),
            }
        )
        self._readout = _seeded_projection(self.embed_dim, 1)
        # lazy model handles
        self._text_model = None
        self._text_tok = None
        self._clip = None
        self._clip_proc = None
        self._text_loaded = False
        self._clip_loaded = False

    # -- encoders -------------------------------------------------------------
    def _encode_text(self, docs: Sequence[str]) -> tuple[np.ndarray, bool]:
        text = " ".join(docs).strip()
        if not text:
            return np.zeros(self.embed_dim, dtype=np.float32), False
        if not self._text_loaded:
            self._text_loaded = True
            if hf_enabled():
                try:
                    from transformers import AutoModel, AutoTokenizer

                    self._text_tok = AutoTokenizer.from_pretrained(self.text_model_name)
                    self._text_model = AutoModel.from_pretrained(self.text_model_name)
                    self._text_model.eval()
                except Exception:
                    self._text_model = None
        if self._text_model is not None:
            try:
                import torch

                tokens = self._text_tok(
                    text, return_tensors="pt", truncation=True, max_length=256
                )
                with torch.no_grad():
                    out = self._text_model(**tokens)
                pooled = out.last_hidden_state.mean(dim=1).squeeze(0).cpu().numpy()
                return _project(pooled, self.embed_dim), True
            except Exception:
                pass
        # deterministic fallback
        from agents.retrieval_agent import _hash_embed

        return _project(_hash_embed(text), self.embed_dim), False

    def _encode_timeseries(self, series: Sequence[float], n_patches: int = 8) -> np.ndarray:
        arr = np.asarray(list(series)[-32:], dtype=np.float32)
        if arr.size == 0:
            return np.zeros(self.embed_dim, dtype=np.float32)
        if arr.size < n_patches:
            arr = np.pad(arr, (n_patches - arr.size, 0), mode="edge")
        patches = np.array_split(arr, n_patches)
        feats: List[float] = []
        for patch in patches:
            slope = float(patch[-1] - patch[0])
            feats.extend([float(patch.mean()), float(patch.std()), slope, float(patch[-1])])
        return _project(np.asarray(feats, dtype=np.float32), self.embed_dim)

    def _encode_chart(self, chart_paths: Sequence[str]) -> tuple[np.ndarray, bool]:
        if not chart_paths:
            return np.zeros(self.embed_dim, dtype=np.float32), False
        path = chart_paths[0]
        # Try CLIP first.
        if not self._clip_loaded:
            self._clip_loaded = True
            if hf_enabled():
                try:
                    from transformers import CLIPModel, CLIPProcessor

                    self._clip = CLIPModel.from_pretrained(self.clip_model_name)
                    self._clip_proc = CLIPProcessor.from_pretrained(self.clip_model_name)
                    self._clip.eval()
                except Exception:
                    self._clip = None
        try:
            from PIL import Image

            image = Image.open(path).convert("RGB")
        except Exception:
            return np.zeros(self.embed_dim, dtype=np.float32), False
        if self._clip is not None:
            try:
                import torch

                inputs = self._clip_proc(images=image, return_tensors="pt")
                with torch.no_grad():
                    emb = self._clip.get_image_features(**inputs).squeeze(0).cpu().numpy()
                return _project(emb, self.embed_dim), True
            except Exception:
                pass
        # Pixel-statistics fallback.
        small = np.asarray(image.resize((16, 16)), dtype=np.float32) / 255.0
        return _project(small.ravel(), self.embed_dim), False

    # -- main -----------------------------------------------------------------
    async def run(self, context: ForecastContext) -> AgentOutput:
        series = context.target_series()
        text_vec, text_real = self._encode_text(context.text_docs)
        ts_vec = self._encode_timeseries(series)
        chart_vec, chart_real = self._encode_chart(context.chart_paths)

        fused = self._fusion.fuse([text_vec, ts_vec, chart_vec])
        fusion_signal = float(np.tanh(float((fused @ self._readout).ravel()[0])))

        # Interpretable per-modality signals.
        diffs = np.diff(np.asarray(series[-9:], dtype=float)) if len(series) >= 2 else np.array([0.0])
        vol = float(np.std(diffs)) + 1e-6
        momentum_signal = float(np.tanh(float(np.mean(diffs)) / vol))
        text_tone = _lexical_tone(context.text_docs)
        chart_signal = fusion_signal if chart_real else 0.0

        combined = (
            0.45 * fusion_signal
            + 0.35 * momentum_signal
            + 0.30 * text_tone
            + 0.15 * chart_signal
        )
        scale = clamp(2.0 * vol, 0.25, 1.5)
        delta = scale * float(np.tanh(combined))
        prediction = context.baseline + delta

        signals = [fusion_signal, momentum_signal, text_tone]
        disagreement = float(np.std(signals))
        model_bonus = 0.06 * (int(text_real) + int(chart_real))
        confidence = clamp(0.55 + 0.25 * (1.0 - disagreement) + model_bonus, 0.15, 0.92)

        evidence = {
            "fusion_type": self.fusion_kind,
            "embed_dim": self.embed_dim,
            "modalities": {
                "text": {"used_model": text_real, "tone": round(text_tone, 4)},
                "time_series": {"momentum_signal": round(momentum_signal, 4), "volatility": round(vol, 4)},
                "chart": {"used_clip": chart_real, "path": context.chart_paths[0] if context.chart_paths else None},
            },
            "fusion_signal": round(fusion_signal, 4),
            "combined_signal": round(combined, 4),
            "adjustment_scale": round(scale, 4),
            "delta": round(delta, 4),
            "baseline": round(context.baseline, 4),
        }
        return AgentOutput(
            agent_name=self.name,
            prediction=float(prediction),
            confidence=float(confidence),
            evidence=evidence,
        )
