"""End-to-end demo: synthetic fab, online learning, new-tool ingestion."""

from __future__ import annotations
import json
import random
import time

from interlock import (
    Verdict,
    SensorReading,
    InterlockEvent,
    SensorSpec,
    EquipmentSpec,
    EquipmentRegistry,
    KnowledgeBase,
    CallableRule,
    Feedback,
    RuleBasedClassifier,
    StatisticalClassifier,
    EnsembleClassifier,
    InterlockAgent,
)


def _build_registry() -> EquipmentRegistry:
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


def _build_kb() -> KnowledgeBase:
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


def _synth_events(rng: random.Random, registry: EquipmentRegistry, n: int = 160):
    events, truths = [], []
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


def main():
    rng = random.Random(7)
    registry = _build_registry()
    kb = _build_kb()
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
    main()
