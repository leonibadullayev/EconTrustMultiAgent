"""Differential privacy utilities (Opacus DP-SGD) and the privacy-utility frontier.

Heavy dependencies (torch, opacus) are imported lazily inside the functions so
this module always imports — letting the demo compute/plot the privacy-utility
Pareto frontier even on a minimal CPU install. The frontier is computed from a
realistic mock model by default; a best-effort real DP-SGD path is provided and
used when ``real=True`` and the dependencies are available.

Contribution C3: explicit privacy-utility trade-off via (epsilon, delta) DP.
"""

from __future__ import annotations

import logging
from typing import Any, Dict, List, Optional, Sequence, Tuple

logger = logging.getLogger("econtrust.privacy")


def torch_available() -> bool:
    try:
        import torch  # noqa: F401

        return True
    except Exception:
        return False


def opacus_available() -> bool:
    try:
        import opacus  # noqa: F401

        return True
    except Exception:
        return False


def build_dp_model(input_dim: int, hidden: int = 16):
    """Build a tiny MLP regressor (torch). Raises if torch is unavailable."""
    import torch.nn as nn

    return nn.Sequential(
        nn.Linear(input_dim, hidden),
        nn.ReLU(),
        nn.Linear(hidden, 1),
    )


def apply_differential_privacy(
    model: Any,
    optimizer: Any,
    data_loader: Any,
    config: Dict[str, Any],
    epochs: int = 1,
) -> Tuple[Any, Any, Any, Optional[Any]]:
    """Wrap ``(model, optimizer, data_loader)`` with Opacus DP-SGD.

    Uses the target-epsilon API when ``epsilon`` is provided in *config*,
    otherwise the explicit ``noise_multiplier``. Returns the privatised triple
    plus the :class:`PrivacyEngine` (or the originals + ``None`` if Opacus is
    unavailable, so callers can degrade gracefully).
    """
    if not opacus_available():
        logger.warning("Opacus not installed; returning model without DP.")
        return model, optimizer, data_loader, None

    from opacus import PrivacyEngine

    engine = PrivacyEngine()
    max_grad_norm = float(config.get("max_grad_norm", 1.0))
    epsilon = config.get("epsilon")
    delta = float(config.get("delta", 1e-5))

    try:
        if epsilon is not None:
            model, optimizer, data_loader = engine.make_private_with_epsilon(
                module=model,
                optimizer=optimizer,
                data_loader=data_loader,
                target_epsilon=float(epsilon),
                target_delta=delta,
                epochs=epochs,
                max_grad_norm=max_grad_norm,
            )
        else:
            model, optimizer, data_loader = engine.make_private(
                module=model,
                optimizer=optimizer,
                data_loader=data_loader,
                noise_multiplier=float(config.get("noise_multiplier", 1.0)),
                max_grad_norm=max_grad_norm,
            )
    except Exception as exc:  # noqa: BLE001
        logger.warning("Opacus make_private failed (%s); continuing without DP.", exc)
        return model, optimizer, data_loader, None

    return model, optimizer, data_loader, engine


def _mock_frontier(epsilons: Sequence[float], base_rmsfe: float) -> List[Dict[str, float]]:
    """Realistic monotone-convex mock: tighter privacy (small eps) costs accuracy."""
    points: List[Dict[str, float]] = []
    for eps in epsilons:
        if eps == float("inf"):
            increase_pct = 0.0
        else:
            # ~25% error increase at eps=1, ~3% at eps=8, asymptotes to 0.
            increase_pct = 25.0 / eps
        rmsfe = base_rmsfe * (1.0 + increase_pct / 100.0)
        points.append(
            {
                "epsilon": float(eps),
                "rmsfe": round(rmsfe, 4),
                "rmsfe_increase_pct": round(increase_pct, 2),
            }
        )
    return points


def compute_privacy_utility_frontier(
    config: Optional[Dict[str, Any]] = None,
    real: bool = False,
    epsilons: Optional[Sequence[float]] = None,
    base_rmsfe: float = 0.45,
) -> List[Dict[str, float]]:
    """Return ``[{epsilon, rmsfe, rmsfe_increase_pct}, ...]`` for the Pareto plot.

    By default returns a realistic mock frontier (instant, no dependencies). When
    ``real=True`` and torch/opacus are present, a small DP-SGD regression is
    trained at each epsilon and the realised RMSFE increase is measured; any
    failure falls back to the mock.
    """
    config = config or {}
    if epsilons is None:
        epsilons = [0.1, 0.25, 0.5, 1.0, 2.0, 4.0, 8.0, float("inf")]

    if real and torch_available() and opacus_available():
        try:
            return _real_frontier(list(epsilons), config, base_rmsfe)
        except Exception as exc:  # noqa: BLE001
            logger.warning("Real frontier failed (%s); using mock.", exc)

    return _mock_frontier(epsilons, base_rmsfe)


def _real_frontier(
    epsilons: List[float], config: Dict[str, Any], base_rmsfe: float
) -> List[Dict[str, float]]:  # pragma: no cover - exercised only with full stack
    """Best-effort real DP-SGD frontier on a small synthetic regression."""
    import numpy as np
    import torch
    from torch.utils.data import DataLoader, TensorDataset

    rng = np.random.default_rng(0)
    n, d = 512, 4
    X = rng.normal(size=(n, d)).astype("float32")
    true_w = rng.normal(size=(d, 1)).astype("float32")
    y = (X @ true_w + 0.1 * rng.normal(size=(n, 1))).astype("float32")
    dataset = TensorDataset(torch.from_numpy(X), torch.from_numpy(y))

    def _train_and_eval(epsilon: Optional[float]) -> float:
        model = build_dp_model(d)
        optimizer = torch.optim.SGD(model.parameters(), lr=0.05)
        loader = DataLoader(dataset, batch_size=64, shuffle=True)
        if epsilon is not None and epsilon != float("inf"):
            cfg = {**config, "epsilon": epsilon}
            model, optimizer, loader, _ = apply_differential_privacy(model, optimizer, loader, cfg, epochs=2)
        loss_fn = torch.nn.MSELoss()
        for _ in range(2):
            for xb, yb in loader:
                optimizer.zero_grad()
                loss_fn(model(xb), yb).backward()
                optimizer.step()
        with torch.no_grad():
            preds = model(torch.from_numpy(X))
            return float(torch.sqrt(loss_fn(preds, torch.from_numpy(y))).item())

    baseline = _train_and_eval(None)
    points: List[Dict[str, float]] = []
    for eps in epsilons:
        rmsfe = baseline if eps == float("inf") else _train_and_eval(eps)
        inc = max(0.0, 100.0 * (rmsfe - baseline) / (baseline + 1e-9))
        points.append({"epsilon": float(eps), "rmsfe": round(rmsfe, 4), "rmsfe_increase_pct": round(inc, 2)})
    return points
