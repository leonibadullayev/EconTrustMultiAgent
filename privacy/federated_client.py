"""Federated learning with Flower (FedAvg / FedProx) and optional local DP.

:class:`EconClient` is a Flower ``NumPyClient`` that trains a small regression
model on a client-local shard and (optionally) applies Opacus DP-SGD locally
before sending updates — the standard federated + local-DP composition.
:func:`run_federated_simulation` wires up a configurable number of clients and
rounds under FedAvg or FedProx.

All heavy imports (flwr, torch) are guarded so this module imports on a minimal
install; the simulation degrades to a ``status: skipped`` result rather than
raising. Contribution C3.
"""

from __future__ import annotations

import logging
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from privacy.dp_utils import apply_differential_privacy, torch_available

logger = logging.getLogger("econtrust.federated")

try:
    import flwr as fl

    FLWR_AVAILABLE = True
except Exception:  # pragma: no cover
    FLWR_AVAILABLE = False


def _client_data(cid: int, n: int = 256, d: int = 4, seed: int = 0) -> Tuple[np.ndarray, np.ndarray]:
    """Deterministic per-client synthetic regression shard (non-IID by client)."""
    rng = np.random.default_rng(seed + cid)
    X = rng.normal(loc=0.1 * cid, size=(n, d)).astype("float32")
    true_w = rng.normal(size=(d, 1)).astype("float32")
    y = (X @ true_w + 0.1 * rng.normal(size=(n, 1))).astype("float32")
    return X, y


if FLWR_AVAILABLE and torch_available():
    import torch
    from torch.utils.data import DataLoader, TensorDataset

    from privacy.dp_utils import build_dp_model

    class EconClient(fl.client.NumPyClient):  # type: ignore[misc]
        """Flower client training a local regressor with optional FedProx + DP."""

        def __init__(self, X: np.ndarray, y: np.ndarray, client_config: Optional[Dict[str, Any]] = None) -> None:
            self.cfg = client_config or {}
            self.model = build_dp_model(X.shape[1])
            self.X = torch.from_numpy(X)
            self.y = torch.from_numpy(y)
            self.dataset = TensorDataset(self.X, self.y)
            self.local_epochs = int(self.cfg.get("local_epochs", 1))
            self.proximal_mu = float(self.cfg.get("proximal_mu", 0.0))
            self.dp_config = self.cfg.get("differential_privacy")

        # -- parameter (de)serialisation -------------------------------------
        def get_parameters(self, config: Optional[Dict[str, Any]] = None) -> List[np.ndarray]:
            return [p.detach().cpu().numpy() for p in self.model.parameters()]

        def set_parameters(self, parameters: List[np.ndarray]) -> None:
            for param, new in zip(self.model.parameters(), parameters):
                param.data = torch.tensor(new, dtype=param.dtype)

        # -- federated hooks --------------------------------------------------
        def fit(self, parameters: List[np.ndarray], config: Dict[str, Any]) -> Tuple[List[np.ndarray], int, Dict[str, Any]]:
            self.set_parameters(parameters)
            global_params = [p.detach().clone() for p in self.model.parameters()]
            optimizer = torch.optim.SGD(self.model.parameters(), lr=0.05)
            loader = DataLoader(self.dataset, batch_size=32, shuffle=True)

            if self.dp_config and self.dp_config.get("enabled"):
                self.model, optimizer, loader, _ = apply_differential_privacy(
                    self.model, optimizer, loader, self.dp_config, epochs=self.local_epochs
                )

            mu = float(config.get("proximal_mu", self.proximal_mu))
            loss_fn = torch.nn.MSELoss()
            self.model.train()
            for _ in range(self.local_epochs):
                for xb, yb in loader:
                    optimizer.zero_grad()
                    loss = loss_fn(self.model(xb), yb)
                    if mu > 0:  # FedProx proximal term
                        prox = sum(
                            ((p - g) ** 2).sum()
                            for p, g in zip(self.model.parameters(), global_params)
                        )
                        loss = loss + (mu / 2.0) * prox
                    loss.backward()
                    optimizer.step()
            return self.get_parameters(), len(self.dataset), {"loss": float(loss.detach().item())}

        def evaluate(self, parameters: List[np.ndarray], config: Dict[str, Any]) -> Tuple[float, int, Dict[str, Any]]:
            self.set_parameters(parameters)
            self.model.eval()
            loss_fn = torch.nn.MSELoss()
            with torch.no_grad():
                loss = float(loss_fn(self.model(self.X), self.y).item())
            return loss, len(self.dataset), {"rmse": float(np.sqrt(loss))}

else:  # pragma: no cover - minimal-install stub

    class EconClient:  # type: ignore[no-redef]
        """Stub raised when flwr/torch are unavailable."""

        def __init__(self, *args: Any, **kwargs: Any) -> None:
            raise ImportError(
                "EconClient requires 'flwr' and 'torch'. Install them or run the "
                "privacy-utility frontier in mock mode (the default)."
            )


def run_federated_simulation(
    config: Optional[Dict[str, Any]] = None,
    num_clients: Optional[int] = None,
    rounds: Optional[int] = None,
) -> Dict[str, Any]:
    """Run a Flower simulation under FedAvg/FedProx; skip gracefully if unavailable.

    Returns a status dict (``status`` is ``completed`` or ``skipped``) rather than
    raising, so the demo can call it unconditionally.
    """
    fed = (config or {}).copy()
    strategy_name = str(fed.get("strategy", "fedavg")).lower()
    if not (FLWR_AVAILABLE and torch_available()):
        return {
            "status": "skipped",
            "reason": "flwr and/or torch not installed",
            "strategy": strategy_name,
        }

    try:
        n_clients = int(num_clients or fed.get("num_clients", 5))
        n_rounds = int(rounds or fed.get("rounds", 3))
        mu = float(fed.get("proximal_mu", 0.1))
        dp_cfg = fed.get("differential_privacy")

        def client_fn(cid: str):
            X, y = _client_data(int(cid))
            client = EconClient(
                X, y,
                {"proximal_mu": mu, "local_epochs": int(fed.get("local_epochs", 1)),
                 "differential_privacy": dp_cfg},
            )
            return client.to_client() if hasattr(client, "to_client") else client

        if strategy_name == "fedprox":
            strategy = fl.server.strategy.FedProx(proximal_mu=mu, min_available_clients=n_clients)
        else:
            strategy = fl.server.strategy.FedAvg(min_available_clients=n_clients)

        history = fl.simulation.start_simulation(
            client_fn=client_fn,
            num_clients=n_clients,
            config=fl.server.ServerConfig(num_rounds=n_rounds),
            strategy=strategy,
        )
        return {
            "status": "completed",
            "strategy": strategy_name,
            "clients": n_clients,
            "rounds": n_rounds,
            "losses_distributed": getattr(history, "losses_distributed", None),
        }
    except Exception as exc:  # noqa: BLE001
        logger.warning("Federated simulation failed: %s", exc)
        return {"status": "error", "reason": str(exc), "strategy": strategy_name}
