"""Privacy package: federated learning (Flower) and differential privacy (Opacus)."""

from privacy.dp_utils import (
    apply_differential_privacy,
    compute_privacy_utility_frontier,
    opacus_available,
    torch_available,
)
from privacy.federated_client import EconClient, run_federated_simulation

__all__ = [
    "apply_differential_privacy",
    "compute_privacy_utility_frontier",
    "torch_available",
    "opacus_available",
    "EconClient",
    "run_federated_simulation",
]
