"""Federated agent network — many sites, each with local InterlockAgent.

Each site processes events locally and never shares raw data. Only model
parameters (per-class statistics) are exchanged during sync rounds. This
mirrors real fab privacy: site A's recipe details don't leak to site B,
but accumulated diagnostic knowledge does.
"""

from __future__ import annotations
from dataclasses import dataclass, field

from ...agent import InterlockAgent
from ...domain import Feedback
from .aggregator import fedavg_statistical
from .context_window import ContextWindow


@dataclass
class FederatedAgent:
    """A single site's agent + its local context window."""
    site_id: str
    agent: InterlockAgent
    context: ContextWindow = field(default_factory=lambda: ContextWindow(200))
    events_processed: int = 0

    def handle_event(self, event):
        diag = self.agent.diagnose(event)
        self.events_processed += 1
        return diag

    def receive_feedback(self, feedback: Feedback, event=None):
        self.agent.observe_feedback(feedback)
        if event is not None:
            self.context.observe(event, feedback.true_verdict)


class FederatedNetwork:
    """Manages multiple FederatedAgents + sync rounds."""

    def __init__(self):
        self.sites: dict = {}

    def register_site(self, fed_agent: FederatedAgent):
        self.sites[fed_agent.site_id] = fed_agent

    def all_sites(self) -> list:
        return list(self.sites.values())

    def sync_round(self):
        """FedAvg-style sync: average StatisticalClassifier stats across sites,
        broadcast back. Drift monitors are also merged for global accuracy."""
        if len(self.sites) < 2:
            return {"sites": len(self.sites), "synced": False, "reason": "need >=2 sites"}

        statistical_classifiers = []
        for s in self.sites.values():
            from ...classifiers.ensemble import EnsembleClassifier
            from ...classifiers.statistical import StatisticalClassifier
            members = getattr(s.agent.classifier, "members", [(s.agent.classifier, 1.0)])
            for c, _ in members:
                if isinstance(c, StatisticalClassifier):
                    statistical_classifiers.append(c)

        if len(statistical_classifiers) < 2:
            return {"sites": len(self.sites), "synced": False, "reason": "no StatisticalClassifiers"}

        merged_stats = fedavg_statistical(statistical_classifiers)
        for clf in statistical_classifiers:
            clf.stats.clear()
            clf.stats.update(merged_stats)

        return {
            "sites": len(self.sites),
            "synced": True,
            "stat_keys": len(merged_stats),
            "total_events": sum(s.events_processed for s in self.sites.values()),
        }

    def global_accuracy(self) -> float:
        accs = [s.agent.health()["rolling_accuracy"] for s in self.sites.values()]
        return sum(accs) / len(accs) if accs else 1.0
