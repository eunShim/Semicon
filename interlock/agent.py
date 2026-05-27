"""Agent orchestrator — wires registry, KB, classifier, explainer, drift monitor."""

from __future__ import annotations

from .domain import Verdict, InterlockEvent, Explanation, Diagnosis, Feedback
from .equipment import EquipmentRegistry, EquipmentSpec
from .knowledge import KnowledgeBase, Rule
from .classifiers import Classifier
from .explainer import Explainer
from .learning import DriftMonitor


class InterlockAgent:
    def __init__(
        self,
        registry: EquipmentRegistry,
        kb: KnowledgeBase,
        classifier: Classifier,
        explainer: Explainer = None,
        drift_monitor: DriftMonitor = None,
    ):
        self.registry = registry
        self.kb = kb
        self.classifier = classifier
        self.explainer = explainer or Explainer()
        self.drift = drift_monitor or DriftMonitor()
        self._rule_lookup: dict = {r.rule_id: r for r in kb.all()}
        self._pending: dict = {}

    def register_equipment(self, spec: EquipmentSpec) -> None:
        self.registry.register(spec)

    def add_rule(self, rule: Rule) -> None:
        self.kb.add(rule)
        self._rule_lookup[rule.rule_id] = rule

    def diagnose(self, event: InterlockEvent) -> Diagnosis:
        eq = self.registry.get(event.equipment_id)
        if eq is None:
            expl = Explanation(
                summary=f"Unknown equipment '{event.equipment_id}'. Register before diagnosis.",
                contributing_rules=[],
                sensor_deviations={},
                confidence=0.0,
            )
            return Diagnosis(event_id=event.event_id, verdict=Verdict.UNKNOWN, explanation=expl)

        rules = self.kb.applicable(event, eq)
        verdict, conf, rule_ids, devs = self.classifier.classify(event, eq, rules)
        explanation = self.explainer.explain(event, eq, verdict, conf, rule_ids, devs, self._rule_lookup)
        self._pending[event.event_id] = (event, eq, verdict)
        return Diagnosis(event_id=event.event_id, verdict=verdict, explanation=explanation)

    def observe_feedback(self, feedback: Feedback) -> None:
        ctx = self._pending.pop(feedback.event_id, None)
        if ctx is None:
            return
        event, eq, predicted = ctx
        self.classifier.observe(event, eq, feedback.true_verdict)
        self.drift.record(predicted, feedback.true_verdict)

    def health(self) -> dict:
        return {
            "rolling_accuracy": round(self.drift.accuracy(), 3),
            "drift_detected": self.drift.drift_detected(),
            "equipment_count": len(self.registry.all()),
            "rule_count": len(self.kb.all()),
        }
