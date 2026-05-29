"""Hybrid LLM-econometric forecasting agent.

Two stages:

1. **Bayesian VAR baseline** — a vector-autoregression estimated with a
   Minnesota-style Gaussian prior, implemented as ridge regression on the
   stacked-lag design matrix (no external solver required, numerically robust on
   short/collinear macro panels). Falls back to a random-walk-with-drift when
   there is too little data.
2. **Residual correction** — either a small LLM (e.g. ``microsoft/phi-2``,
   enabled with ``ECONTRUST_ENABLE_LLM=1``) reasoning over the recent trajectory,
   or, by default, a statistical correction from the recent in-sample bias.

Contribution C1/C4: an interpretable econometric core with an LLM refinement
layer and fully logged provenance of which path was taken.
"""

from __future__ import annotations

import re
from typing import Any, Dict, List, Sequence, Tuple

import numpy as np

from agents.base import AgentOutput, BaseAgent, ForecastContext
from utils import clamp, llm_enabled, naive_baseline


class ForecastingAgent(BaseAgent):
    """BVAR baseline plus an LLM/statistical residual correction."""

    name = "forecasting"

    def __init__(self, config: Dict[str, Any] | None = None, name: str | None = None) -> None:
        super().__init__(config, name)
        self.lags = int(self.config.get("lags", 2))
        self.prior_lambda = float(self.config.get("prior_lambda", 5.0))
        self.use_llm_residual = bool(self.config.get("use_llm_residual", True))
        self.llm_model_name = str(self.config.get("llm_model", "microsoft/phi-2"))
        self._llm = None
        self._llm_loaded = False

    # -- Bayesian VAR ---------------------------------------------------------
    def _bvar_forecast(
        self, series: Dict[str, Sequence[float]], target: str, horizon: int
    ) -> Tuple[float, float, np.ndarray, List[str]]:
        """Return ``(point_forecast, r2, target_residuals, variable_names)``."""
        names = sorted(k for k, v in series.items() if len(v) > 0)
        if target not in names:
            raise ValueError(f"Target '{target}' not present in series")
        lengths = {len(series[n]) for n in names}
        if len(lengths) != 1:
            # Align to the shortest series.
            min_len = min(lengths)
            data = np.column_stack([np.asarray(series[n][-min_len:], dtype=float) for n in names])
        else:
            data = np.column_stack([np.asarray(series[n], dtype=float) for n in names])

        n_obs, k = data.shape
        p = self.lags
        if n_obs <= p + 3:
            raise ValueError("Insufficient observations for BVAR")

        target_y = data[p:, names.index(target)]
        Y = data[p:]                                  # (T-p, k)
        rows: List[List[float]] = []
        for t in range(p, n_obs):
            row = [1.0]
            for lag in range(1, p + 1):
                row.extend(data[t - lag].tolist())
            rows.append(row)
        X = np.asarray(rows, dtype=float)             # (T-p, 1 + k*p)

        n_features = X.shape[1]
        reg = self.prior_lambda * np.eye(n_features)
        reg[0, 0] = 0.0                               # do not shrink the intercept
        coeffs = np.linalg.solve(X.T @ X + reg, X.T @ Y)   # (n_features, k)

        residuals = Y - X @ coeffs
        target_idx = names.index(target)
        var_resid = float(np.var(residuals[:, target_idx]))
        var_y = float(np.var(target_y)) + 1e-9
        r2 = clamp(1.0 - var_resid / var_y, 0.0, 1.0)

        history: List[np.ndarray] = [data[i] for i in range(n_obs - p, n_obs)]
        last_forecast = history[-1]
        for _ in range(max(1, horizon)):
            row = [1.0]
            for lag in range(1, p + 1):
                row.extend(history[-lag].tolist())
            last_forecast = np.asarray(row, dtype=float) @ coeffs
            history.append(last_forecast)

        return float(last_forecast[target_idx]), r2, residuals[:, target_idx], names

    # -- residual correction --------------------------------------------------
    def _load_llm(self) -> None:
        if self._llm_loaded:
            return
        self._llm_loaded = True
        if not (self.use_llm_residual and llm_enabled()):
            return
        try:
            from transformers import pipeline

            self._llm = pipeline("text-generation", model=self.llm_model_name)
        except Exception:
            self._llm = None

    def _llm_residual(self, context: ForecastContext, bvar_point: float) -> Tuple[float, str]:
        self._load_llm()
        if self._llm is None:
            return 0.0, "llm_unavailable"
        try:
            recent = context.target_series()[-6:]
            prompt = (
                "You are an econometric assistant. Given recent quarterly values "
                f"of {context.target}: {['%.2f' % v for v in recent]} and a baseline "
                f"forecast of {bvar_point:.2f}, output ONLY a small numeric residual "
                "correction between -1 and 1.\nResidual:"
            )
            text = self._llm(prompt, max_new_tokens=8, do_sample=False)[0]["generated_text"]
            tail = text[len(prompt):]
            match = re.search(r"-?\d+\.?\d*", tail)
            if not match:
                return 0.0, "llm_parse_failed"
            return clamp(float(match.group()), -1.0, 1.0), "llm"
        except Exception:
            return 0.0, "llm_error"

    def _statistical_residual(self, target_residuals: np.ndarray) -> Tuple[float, str]:
        if target_residuals.size == 0:
            return 0.0, "statistical"
        recent_bias = float(np.mean(target_residuals[-4:]))
        return 0.5 * recent_bias, "statistical"

    # -- main -----------------------------------------------------------------
    async def run(self, context: ForecastContext) -> AgentOutput:
        horizon = max(1, context.horizon)
        method = "BVAR(ridge, Minnesota-style prior)"
        try:
            bvar_point, r2, target_resid, names = self._bvar_forecast(
                context.series, context.target, horizon
            )
        except Exception as exc:
            # Robust fallback keeps the agent contributing.
            bvar_point = naive_baseline(context.target_series(), horizon)
            r2, target_resid, names = 0.2, np.array([]), [context.target]
            method = f"random-walk-drift (BVAR fallback: {exc})"

        if self.use_llm_residual and llm_enabled():
            correction, source = self._llm_residual(context, bvar_point)
            if source != "llm":  # any LLM problem -> statistical
                correction, source = self._statistical_residual(target_resid)
        else:
            correction, source = self._statistical_residual(target_resid)
            if self.use_llm_residual:
                source = "statistical (LLM disabled; set ECONTRUST_ENABLE_LLM=1)"

        prediction = bvar_point + correction
        confidence = clamp(0.45 + 0.45 * r2 - 0.05 * (horizon - 1), 0.2, 0.95)

        evidence = {
            "method": method,
            "lags": self.lags,
            "prior_lambda": self.prior_lambda,
            "variables": names,
            "bvar_point": round(float(bvar_point), 4),
            "residual_correction": round(float(correction), 4),
            "residual_source": source,
            "in_sample_r2": round(float(r2), 4),
            "horizon": horizon,
        }
        return AgentOutput(
            agent_name=self.name,
            prediction=float(prediction),
            confidence=float(confidence),
            evidence=evidence,
        )
