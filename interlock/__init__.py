"""AI-agent-based semiconductor process interlock analysis framework."""

from .domain import (
    Verdict,
    SensorReading,
    InterlockEvent,
    Explanation,
    Diagnosis,
    Feedback,
)
from .equipment import SensorSpec, EquipmentSpec, EquipmentRegistry
from .knowledge import KnowledgeBase, Rule, CallableRule
from .classifiers import (
    Classifier,
    RuleBasedClassifier,
    StatisticalClassifier,
    EnsembleClassifier,
)
from .explainer import Explainer
from .learning import DriftMonitor
from .agent import InterlockAgent

__version__ = "0.1.0"

__all__ = [
    "Verdict",
    "SensorReading",
    "InterlockEvent",
    "Explanation",
    "Diagnosis",
    "Feedback",
    "SensorSpec",
    "EquipmentSpec",
    "EquipmentRegistry",
    "KnowledgeBase",
    "Rule",
    "CallableRule",
    "Classifier",
    "RuleBasedClassifier",
    "StatisticalClassifier",
    "EnsembleClassifier",
    "Explainer",
    "DriftMonitor",
    "InterlockAgent",
]
