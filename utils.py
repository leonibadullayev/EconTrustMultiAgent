"""Small numeric and reproducibility helpers shared across the system.

Kept dependency-light on purpose: only the standard library and NumPy are
required so that these helpers work even when the heavy ML stack
(torch/transformers/...) is not installed.
"""

from __future__ import annotations

import math
import os
import random
from typing import List, Sequence

import numpy as np


def hf_enabled() -> bool:
    """Whether agents may download/load HuggingFace models.

    Defaults to **off** so a bare ``python demo_run.py`` runs instantly on CPU
    using deterministic fallbacks (no multi-hundred-MB downloads). Set
    ``ECONTRUST_ENABLE_HF=1`` to use the real DistilBERT / CLIP / FinBERT /
    sentence-transformer encoders.
    """
    return os.environ.get("ECONTRUST_ENABLE_HF", "0").strip().lower() in {"1", "true", "yes", "on"}


def llm_enabled() -> bool:
    """Whether the forecasting agent may load the (large) residual-correction LLM.

    Off by default; enable with ``ECONTRUST_ENABLE_LLM=1``.
    """
    return os.environ.get("ECONTRUST_ENABLE_LLM", "0").strip().lower() in {"1", "true", "yes", "on"}


def set_global_seed(seed: int) -> None:
    """Seed Python, NumPy and (if available) torch for reproducible demos."""
    random.seed(seed)
    np.random.seed(seed)
    try:  # torch is optional
        import torch

        torch.manual_seed(seed)
    except Exception:  # pragma: no cover - torch frequently absent on CPU-only
        pass


def naive_baseline(series: Sequence[float], horizon: int = 1) -> float:
    """Return a robust random-walk-with-drift forecast.

    The forecast is ``last_value + horizon * drift`` where *drift* is the mean
    first difference over the (up to) eight most recent observations. This gives
    every agent a sensible shared anchor to refine, keeping their numeric
    predictions on the scale of the target variable.
    """
    values = [float(v) for v in series if v is not None and not math.isnan(float(v))]
    if not values:
        return 0.0
    if len(values) == 1:
        return values[0]
    recent = values[-9:]
    diffs = np.diff(np.asarray(recent, dtype=float))
    drift = float(np.mean(diffs)) if diffs.size else 0.0
    return float(values[-1] + horizon * drift)


def rmsfe(predictions: Sequence[float], actuals: Sequence[float]) -> float:
    """Root mean squared forecast error."""
    preds = np.asarray(list(predictions), dtype=float)
    actual = np.asarray(list(actuals), dtype=float)
    if preds.size == 0:
        return float("nan")
    return float(np.sqrt(np.mean((preds - actual) ** 2)))


def softmax(values: Sequence[float]) -> List[float]:
    """Numerically stable softmax returning a plain list of floats."""
    arr = np.asarray(list(values), dtype=float)
    if arr.size == 0:
        return []
    arr = arr - np.max(arr)
    exp = np.exp(arr)
    total = float(np.sum(exp))
    if total == 0.0:
        return [1.0 / arr.size] * arr.size
    return (exp / total).tolist()


def clamp(value: float, low: float, high: float) -> float:
    """Clamp *value* into the inclusive ``[low, high]`` range."""
    return max(low, min(high, value))
