"""Year 4 — Federated In-Context continual Learning."""

from .federated import FederatedAgent, FederatedNetwork
from .aggregator import fedavg_statistical, merge_drift_monitors
from .context_window import ContextWindow

__all__ = [
    "FederatedAgent",
    "FederatedNetwork",
    "fedavg_statistical",
    "merge_drift_monitors",
    "ContextWindow",
]
