"""
AI Agent-Based Semiconductor Process Interlock Analysis Framework
Samsung Electronics research project (2025.10 - 2030.09)

Pipeline:
    IngestionLayer -> Agent -> [KnowledgeBase + Classifier + Explainer]
                       ^                                    |
                       +---- ContinualLearner <- Feedback --+

The framework is structured as a set of pluggable components in one file so
researchers can swap any layer (knowledge base, classifier, explainer, drift
monitor) without changing the agent contract.
"""

from __future__ import annotations
import math
import json
import random
import time
from abc import ABC, abstractmethod
from collections import defaultdict, deque
from dataclasses import dataclass, field
from enum import Enum
from typing import Callable, Optional


# ============================================================================
# Section 1. Domain types
# ============================================================================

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

    def to_dict(self):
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


# ============================================================================
# Section 2. Equipment registry (supports new tools at any time)
# ============================================================================

@dataclass
class SensorSpec:
    name: str
    nominal: float
    sigma: float
    hard_min: float
    hard_max: float


@dataclass
class EquipmentSpec:
    equipment_id: str
    tool_type: str
    sensor_specs: dict = field(default_factory=dict)

    def spec_for(self, sensor_name: str) -> Optional[SensorSpec]:
        return self.sensor_specs.get(sensor_name)


class EquipmentRegistry:
    def __init__(self):
        self._equipment: dict = {}

    def register(self, spec: EquipmentSpec):
        self._equipment[spec.equipment_id] = spec

    def get(self, equipment_id: str) -> Optional[EquipmentSpec]:
        return self._equipment.get(equipment_id)

    def all(self):
        return list(self._equipment.values())


# ============================================================================
# Section 3. Knowledge base (domain rules)
# ============================================================================

@dataclass
class Rule:
    rule_id: str
    description: str
    applies_to_tool: Optional[str] = None
    interlock_codes: tuple = ()

    def evaluate(self, event: InterlockEvent, equipment: EquipmentSpec):
        raise NotImplementedError


@dataclass
class CallableRule(Rule):
    rule_func: Optional[Callable] = None

    def evaluate(self, event, equipment):
        return self.rule_func(event, equipment) if self.rule_func else (None, "")


class KnowledgeBase:
    def __init__(self):
        self._rules: list = []

    def add(self, rule: Rule):
        self._rules.append(rule)

    def all(self):
        return list(self._rules)

    def applicable(self, event: InterlockEvent, equipment: EquipmentSpec) -> list:
        out = []
        for r in self._rules:
            if r.applies_to_tool and equipment.tool_type != r.applies_to_tool:
                continue
            if r.interlock_codes and event.interlock_code not in r.interlock_codes:
                continue
            out.append(r)
        return out


# ============================================================================
# Section 4. Classifiers (pluggable)
# ============================================================================

class Classifier(ABC):
    @abstractmethod
    def classify(self, event, equipment, rules):
        ...

    def observe(self, event, equipment, true_verdict):
        pass


class RuleBasedClassifier(Classifier):
    def classify(self, event, equipment, rules):
        votes = defaultdict(float)
        fired = []
        for r in rules:
            verdict, _ = r.evaluate(event, equipment)
            if verdict is not None:
                votes[verdict] += 1.0
                fired.append(r.rule_id)
        if not votes:
            return Verdict.UNKNOWN, 0.0, [], {}
        best = max(votes, key=votes.get)
        conf = votes[best] / sum(votes.values())
        return best, conf, fired, {}


def _gauss_logpdf(x, mu, sigma):
    return -0.5 * math.log(2 * math.pi * sigma * sigma) - (x - mu) ** 2 / (2 * sigma * sigma)


class StatisticalClassifier(Classifier):
    """Online Naive-Bayes-style learner over per-sensor z-scores."""

    def __init__(self, prior_genuine: float = 0.5):
        self.prior_genuine = prior_genuine
        self.stats = defaultdict(lambda: {
            "genuine": [0.0, 1.0, 0],
            "nuisance": [0.0, 1.0, 0],
        })

    def _devs(self, event, equipment):
        devs = {}
        for s in event.sensors:
            spec = equipment.spec_for(s.name)
            if spec is None or spec.sigma == 0:
                continue
            devs[s.name] = (s.value - spec.nominal) / spec.sigma
        return devs

    def classify(self, event, equipment, rules):
        devs = self._devs(event, equipment)
        if not devs:
            return Verdict.UNKNOWN, 0.0, [], {}

        log_g = math.log(max(self.prior_genuine, 1e-9))
        log_n = math.log(max(1 - self.prior_genuine, 1e-9))
        for sname, d in devs.items():
            key = (equipment.tool_type, event.interlock_code, sname)
            st = self.stats[key]
            mg, vg, _ = st["genuine"]
            mn, vn, _ = st["nuisance"]
            log_g += _gauss_logpdf(d, mg, math.sqrt(max(vg, 0.01)))
            log_n += _gauss_logpdf(d, mn, math.sqrt(max(vn, 0.01)))

        m = max(log_g, log_n)
        eg = math.exp(log_g - m)
        en = math.exp(log_n - m)
        total = eg + en
        p_g = eg / total if total > 0 else 0.5

        if abs(p_g - 0.5) < 0.1:
            return Verdict.UNKNOWN, max(p_g, 1 - p_g), [], devs
        if p_g > 0.5:
            return Verdict.GENUINE, p_g, [], devs
        return Verdict.NUISANCE, 1 - p_g, [], devs

    def observe(self, event, equipment, true_verdict):
        if true_verdict == Verdict.UNKNOWN:
            return
        devs = self._devs(event, equipment)
        label = "genuine" if true_verdict == Verdict.GENUINE else "nuisance"
        for sname, d in devs.items():
            key = (equipment.tool_type, event.interlock_code, sname)
            mean, var, n = self.stats[key][label]
            n_new = n + 1
            mean_new = mean + (d - mean) / n_new
            var_new = ((n * var + (d - mean) * (d - mean_new)) / n_new) if n > 0 else 1.0
            self.stats[key][label] = [mean_new, max(var_new, 0.01), n_new]


class EnsembleClassifier(Classifier):
    def __init__(self, members):
        total_w = sum(w for _, w in members)
        self.members = [(c, w / total_w) for c, w in members]

    def classify(self, event, equipment, rules):
        scores = defaultdict(float)
        all_rules = []
        all_devs = {}
        for c, w in self.members:
            v, conf, rs, devs = c.classify(event, equipment, rules)
            all_rules.extend(rs)
            all_devs.update(devs)
            if v == Verdict.UNKNOWN:
                continue
            scores[v] += w * conf
        if not scores:
            return Verdict.UNKNOWN, 0.0, all_rules, all_devs
        best = max(scores, key=scores.get)
        total = sum(scores.values())
        conf = scores[best] / total if total > 0 else 0.0
        return best, conf, all_rules, all_devs

    def observe(self, event, equipment, true_verdict):
        for c, _ in self.members:
            c.observe(event, equipment, true_verdict)


# ============================================================================
# Section 5. Explainer (XAI layer)
# ============================================================================

class Explainer:
    def explain(self, event, equipment, verdict, confidence, rule_ids, devs, rule_lookup):
        parts = []
        if verdict == Verdict.GENUINE:
            parts.append(f"Interlock {event.interlock_code} on {event.equipment_id} judged GENUINE.")
        elif verdict == Verdict.NUISANCE:
            parts.append(f"Interlock {event.interlock_code} on {event.equipment_id} appears NUISANCE.")
        else:
            parts.append(f"Insufficient evidence for interlock {event.interlock_code} on {event.equipment_id}.")

        if devs:
            top = sorted(devs.items(), key=lambda kv: abs(kv[1]), reverse=True)[:3]
            parts.append("Top deviations: " + ", ".join(f"{n}={d:+.2f}σ" for n, d in top) + ".")

        if rule_ids:
            descs = [f"[{rid}] {rule_lookup[rid].description}" for rid in rule_ids if rid in rule_lookup]
            if descs:
                parts.append("Rules fired: " + "; ".join(descs) + ".")

        parts.append(f"Confidence: {confidence:.1%}.")

        return Explanation(
            summary=" ".join(parts),
            contributing_rules=list(rule_ids),
            sensor_deviations=devs,
            confidence=confidence,
        )


# ============================================================================
# Section 6. Continual-learning drift monitor
# ============================================================================

class DriftMonitor:
    def __init__(self, window: int = 100, threshold: float = 0.7):
        self.window = window
        self.threshold = threshold
        self.recent = deque(maxlen=window)

    def record(self, predicted: Verdict, actual: Verdict):
        self.recent.append(predicted == actual)

    def accuracy(self) -> float:
        return sum(self.recent) / len(self.recent) if self.recent else 1.0

    def drift_detected(self) -> bool:
        return len(self.recent) >= self.window // 2 and self.accuracy() < self.threshold


# ============================================================================
# Section 7. Agent (orchestrator)
# ============================================================================

class InterlockAgent:
    def __init__(self, registry, kb, classifier, explainer=None, drift_monitor=None):
        self.registry = registry
        self.kb = kb
        self.classifier = classifier
        self.explainer = explainer or Explainer()
        self.drift = drift_monitor or DriftMonitor()
        self._rule_lookup = {r.rule_id: r for r in kb.all()}
        self._pending = {}

    def register_equipment(self, spec):
        self.registry.register(spec)

    def add_rule(self, rule):
        self.kb.add(rule)
        self._rule_lookup[rule.rule_id] = rule

    def diagnose(self, event: InterlockEvent) -> Diagnosis:
        eq = self.registry.get(event.equipment_id)
        if eq is None:
            expl = Explanation(
                summary=f"Unknown equipment '{event.equipment_id}'. Register before diagnosis.",
                contributing_rules=[], sensor_deviations={}, confidence=0.0,
            )
            return Diagnosis(event_id=event.event_id, verdict=Verdict.UNKNOWN, explanation=expl)

        rules = self.kb.applicable(event, eq)
        verdict, conf, rule_ids, devs = self.classifier.classify(event, eq, rules)
        explanation = self.explainer.explain(event, eq, verdict, conf, rule_ids, devs, self._rule_lookup)
        self._pending[event.event_id] = (event, eq, verdict)
        return Diagnosis(event_id=event.event_id, verdict=verdict, explanation=explanation)

    def observe_feedback(self, feedback: Feedback):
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


# ============================================================================
# Section 8. Demo: synthetic fab, online learning, runtime tool registration
# ============================================================================

def _build_demo_registry():
    reg = EquipmentRegistry()
    reg.register(EquipmentSpec(
        equipment_id="ETCH-01",
        tool_type="etcher",
        sensor_specs={
            "chamber_pressure": SensorSpec("chamber_pressure", 10.0, 1.0, 0.0, 20.0),
            "temperature": SensorSpec("temperature", 200.0, 5.0, 100.0, 400.0),
        },
    ))
    return reg


def _build_demo_kb():
    kb = KnowledgeBase()

    def pressure_rule(event, equipment):
        p = event.sensor("chamber_pressure")
        spec = equipment.spec_for("chamber_pressure")
        if p is None or spec is None:
            return None, ""
        if p > spec.hard_max:
            return Verdict.GENUINE, f"pressure {p:.2f} > hard_max {spec.hard_max}"
        if abs(p - spec.nominal) < spec.sigma * 0.5:
            return Verdict.NUISANCE, f"pressure {p:.2f} near nominal"
        return None, ""

    def temp_rule(event, equipment):
        t = event.sensor("temperature")
        spec = equipment.spec_for("temperature")
        if t is None or spec is None:
            return None, ""
        z = (t - spec.nominal) / spec.sigma
        if abs(z) > 4:
            return Verdict.GENUINE, f"temperature z={z:+.1f} extreme"
        if abs(z) < 1:
            return Verdict.NUISANCE, "temperature within 1 sigma"
        return None, ""

    kb.add(CallableRule(
        rule_id="R-PRESS-001",
        description="Pressure beyond hard limit = genuine; near nominal = nuisance",
        applies_to_tool="etcher",
        interlock_codes=("PRESS_HIGH",),
        rule_func=pressure_rule,
    ))
    kb.add(CallableRule(
        rule_id="R-TEMP-001",
        description="Temperature beyond 4 sigma = genuine; within 1 sigma = nuisance",
        applies_to_tool=None,
        interlock_codes=("TEMP_OOR",),
        rule_func=temp_rule,
    ))
    return kb


def _synth_events(rng, registry, n=160):
    events = []
    truths = []
    eq = registry.get("ETCH-01")
    p_spec = eq.spec_for("chamber_pressure")
    t_spec = eq.spec_for("temperature")

    for i in range(n):
        is_genuine = rng.random() < 0.45
        code = "PRESS_HIGH" if rng.random() < 0.5 else "TEMP_OOR"

        if is_genuine and code == "PRESS_HIGH":
            pressure = rng.uniform(p_spec.hard_max * 1.05, p_spec.hard_max * 1.3)
            temp = rng.gauss(t_spec.nominal, t_spec.sigma)
        elif is_genuine and code == "TEMP_OOR":
            pressure = rng.gauss(p_spec.nominal, p_spec.sigma)
            temp = t_spec.nominal + rng.choice([-1, 1]) * rng.uniform(t_spec.sigma * 4.5, t_spec.sigma * 6)
        else:
            pressure = rng.gauss(p_spec.nominal, p_spec.sigma * 0.4)
            temp = rng.gauss(t_spec.nominal, t_spec.sigma * 0.4)

        events.append(InterlockEvent(
            event_id=f"EV-{i:03d}",
            equipment_id="ETCH-01",
            recipe_step="MAIN_ETCH",
            timestamp=time.time() + i,
            interlock_code=code,
            sensors=(
                SensorReading("chamber_pressure", pressure, "Torr"),
                SensorReading("temperature", temp, "C"),
            ),
        ))
        truths.append(Verdict.GENUINE if is_genuine else Verdict.NUISANCE)
    return events, truths


def demo():
    rng = random.Random(7)
    registry = _build_demo_registry()
    kb = _build_demo_kb()
    classifier = EnsembleClassifier([
        (RuleBasedClassifier(), 1.0),
        (StatisticalClassifier(), 1.0),
    ])
    agent = InterlockAgent(registry, kb, classifier)

    events, truths = _synth_events(rng, registry, n=160)
    split = 100

    print("=" * 72)
    print(f"Phase 1 - cold start with online feedback (events 0..{split-1})")
    print("=" * 72)
    correct = 0
    for ev, truth in zip(events[:split], truths[:split]):
        diag = agent.diagnose(ev)
        if diag.verdict == truth:
            correct += 1
        agent.observe_feedback(Feedback(ev.event_id, truth))
    print(f"Training accuracy : {correct/split:.1%}")
    print(f"Agent health      : {json.dumps(agent.health())}")

    print()
    print("=" * 72)
    print(f"Phase 2 - holdout (events {split}..{len(events)-1}), no further learning")
    print("=" * 72)
    correct = 0
    samples = []
    for ev, truth in zip(events[split:], truths[split:]):
        diag = agent.diagnose(ev)
        if diag.verdict == truth:
            correct += 1
        if len(samples) < 3:
            samples.append((diag, truth))
    print(f"Holdout accuracy  : {correct/(len(events)-split):.1%}")

    print("\nSample diagnoses (first 3 holdout):")
    for diag, truth in samples:
        print(f"\n  [{diag.event_id}] truth={truth.value}, predicted={diag.verdict.value}")
        print(f"    {diag.explanation.summary}")

    print()
    print("=" * 72)
    print("Phase 3 - register a brand-new tool type at runtime (CVD)")
    print("=" * 72)
    agent.register_equipment(EquipmentSpec(
        equipment_id="CVD-07",
        tool_type="cvd",
        sensor_specs={
            "chamber_pressure": SensorSpec("chamber_pressure", 2.0, 0.2, 0.0, 5.0),
            "temperature": SensorSpec("temperature", 450.0, 10.0, 300.0, 700.0),
        },
    ))
    new_ev = InterlockEvent(
        event_id="EV-NEW-001",
        equipment_id="CVD-07",
        recipe_step="DEPOSITION",
        timestamp=time.time(),
        interlock_code="TEMP_OOR",
        sensors=(
            SensorReading("chamber_pressure", 2.05, "Torr"),
            SensorReading("temperature", 510.0, "C"),
        ),
    )
    diag = agent.diagnose(new_ev)
    print(f"\nNew-tool diagnosis:")
    print(f"  verdict={diag.verdict.value}")
    print(f"  {diag.explanation.summary}")


if __name__ == "__main__":
    demo()
