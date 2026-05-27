"""Domain types passed between framework components."""

from __future__ import annotations
from dataclasses import dataclass
from enum import Enum
from typing import Optional


class Verdict(Enum):
    GENUINE = "genuine"
    NUISANCE = "nuisance"
    UNKNOWN = "unknown"


@dataclass(frozen=True)
class SensorReading:
    name: str
    value: float
    unit: str = ""


@dataclass
class InterlockEvent:
    event_id: str
    equipment_id: str
    recipe_step: str
    timestamp: float
    interlock_code: str
    sensors: tuple

    def sensor(self, name: str) -> Optional[float]:
        for s in self.sensors:
            if s.name == name:
                return s.value
        return None


@dataclass
class Explanation:
    summary: str
    contributing_rules: list
    sensor_deviations: dict
    confidence: float


@dataclass
class Diagnosis:
    event_id: str
    verdict: Verdict
    explanation: Explanation

    def to_dict(self) -> dict:
        return {
            "event_id": self.event_id,
            "verdict": self.verdict.value,
            "summary": self.explanation.summary,
            "rules": self.explanation.contributing_rules,
            "deviations": self.explanation.sensor_deviations,
            "confidence": round(self.explanation.confidence, 3),
        }


@dataclass
class Feedback:
    event_id: str
    true_verdict: Verdict
    engineer_note: str = ""
