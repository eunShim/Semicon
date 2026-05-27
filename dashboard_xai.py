"""Explainable-AI compute helpers for the dashboard.

Pure functions — no Streamlit calls, no agent state mutation.
Each helper takes an InterlockAgent and an event, returns structured data
the UI layer can render however it likes.
"""

from __future__ import annotations
import math
from typing import Iterable

from interlock import (
    Verdict,
    SensorReading,
    InterlockEvent,
    InterlockAgent,
    EquipmentSpec,
)


def sensor_devs(event: InterlockEvent, equipment: EquipmentSpec) -> dict:
    """Per-sensor z-score = (value − nominal) / sigma."""
    devs = {}
    for s in event.sensors:
        spec = equipment.spec_for(s.name)
        if spec and spec.sigma > 0:
            devs[s.name] = (s.value - spec.nominal) / spec.sigma
    return devs


def diagnose_clean(agent: InterlockAgent, event: InterlockEvent):
    """Classify without recording side effects (no _pending mutation).

    Returns (verdict, confidence, fired_rule_ids, deviations).
    """
    eq = agent.registry.get(event.equipment_id)
    if eq is None:
        return Verdict.UNKNOWN, 0.0, [], {}
    rules = agent.kb.applicable(event, eq)
    return agent.classifier.classify(event, eq, rules)


def per_classifier_inspection(agent: InterlockAgent, event: InterlockEvent) -> list:
    """Each ensemble member's individual verdict, confidence, weight.

    Reveals how the ensemble's final verdict was composed.
    """
    eq = agent.registry.get(event.equipment_id)
    if eq is None:
        return []
    rules = agent.kb.applicable(event, eq)
    results = []
    members = getattr(agent.classifier, "members", [(agent.classifier, 1.0)])
    for clf, weight in members:
        v, conf, fired, _ = clf.classify(event, eq, rules)
        results.append({
            "name": type(clf).__name__,
            "weight": round(weight, 3),
            "verdict": v.value,
            "confidence": round(conf, 4),
            "fired_rules": list(fired),
            "contribution": round(weight * conf, 4) if v != Verdict.UNKNOWN else 0.0,
        })
    return results


def rule_trace(agent: InterlockAgent, event: InterlockEvent) -> list:
    """Every KB rule with: applicable? fired? reasoning.

    This is the rule-level WHY behind a verdict.
    """
    eq = agent.registry.get(event.equipment_id)
    if eq is None:
        return []
    applicable = set(id(r) for r in agent.kb.applicable(event, eq))
    out = []
    for r in agent.kb.all():
        if id(r) in applicable:
            verdict, reasoning = r.evaluate(event, eq)
            if verdict is None:
                status = "applicable_silent"
                outcome = "—"
                why = reasoning or "조건 미충족 (회색지대)"
            else:
                status = "fired"
                outcome = verdict.value
                why = reasoning or "조건 충족"
        else:
            tool_filter = r.applies_to_tool or "any"
            code_filter = list(r.interlock_codes) or ["any"]
            status = "not_applicable"
            outcome = "—"
            why = f"적용 범위: tool={tool_filter}, codes={code_filter}"
        out.append({
            "rule_id": r.rule_id,
            "description": r.description,
            "status": status,
            "outcome": outcome,
            "reasoning": why,
        })
    return out


def counterfactual_sweep(
    agent: InterlockAgent,
    event: InterlockEvent,
    sensor_name: str,
    n_steps: int = 30,
) -> list:
    """Sweep one sensor's value over its plausible range, holding others
    constant. Returns [{value, verdict, confidence}, ...] for plotting and
    finding verdict-flip thresholds.
    """
    eq = agent.registry.get(event.equipment_id)
    if eq is None:
        return []
    spec = eq.spec_for(sensor_name)
    if spec is None:
        return []

    lo = spec.hard_min - spec.sigma * 2
    hi = spec.hard_max + spec.sigma * 5
    if hi <= lo:
        return []

    results = []
    original_sensors = list(event.sensors)
    for i in range(n_steps):
        val = lo + (hi - lo) * i / (n_steps - 1)
        new_sensors = tuple(
            SensorReading(s.name, val if s.name == sensor_name else s.value, s.unit)
            for s in original_sensors
        )
        cf_event = InterlockEvent(
            event_id=event.event_id + f"#cf{i}",
            equipment_id=event.equipment_id,
            recipe_step=event.recipe_step,
            timestamp=event.timestamp,
            interlock_code=event.interlock_code,
            sensors=new_sensors,
        )
        v, conf, _, _ = diagnose_clean(agent, cf_event)
        results.append({
            "value": round(val, 4),
            "verdict": v.value,
            "confidence": round(conf, 4),
        })
    return results


def flip_points(sweep: list) -> list:
    """From a counterfactual sweep, extract value ranges per verdict."""
    if not sweep:
        return []
    bands = []
    cur_verdict = sweep[0]["verdict"]
    band_start = sweep[0]["value"]
    for i, row in enumerate(sweep[1:], 1):
        if row["verdict"] != cur_verdict:
            bands.append({
                "verdict": cur_verdict,
                "lo": round(band_start, 3),
                "hi": round(sweep[i - 1]["value"], 3),
            })
            cur_verdict = row["verdict"]
            band_start = row["value"]
    bands.append({
        "verdict": cur_verdict,
        "lo": round(band_start, 3),
        "hi": round(sweep[-1]["value"], 3),
    })
    return bands


def find_similar_events(
    event: InterlockEvent,
    equipment: EquipmentSpec,
    history: Iterable[dict],
    k: int = 5,
) -> list:
    """K-NN over per-sensor z-score vectors among same-equipment history.

    Returns top-k closest events (excluding the query event itself).
    """
    devs_now = sensor_devs(event, equipment)
    sensor_names = sorted(devs_now.keys())
    if not sensor_names:
        return []
    vec_now = [devs_now[n] for n in sensor_names]

    candidates = []
    for h in history:
        h_event = h["event"]
        if h_event.equipment_id != event.equipment_id:
            continue
        if h_event.event_id == event.event_id:
            continue

        h_devs = sensor_devs(h_event, equipment)
        vec_h = [h_devs.get(n, 0.0) for n in sensor_names]
        d = math.sqrt(sum((a - b) ** 2 for a, b in zip(vec_now, vec_h)))
        candidates.append((d, h))

    candidates.sort(key=lambda x: x[0])
    return [(round(d, 3), h) for d, h in candidates[:k]]


def rule_fire_stats(agent: InterlockAgent, history: Iterable[dict]) -> list:
    """Per-rule statistics across the recorded history: fire count, hit rate."""
    by_rule = {r.rule_id: {
        "rule_id": r.rule_id,
        "description": r.description,
        "applies_to_tool": r.applies_to_tool or "any",
        "interlock_codes": ", ".join(r.interlock_codes) if r.interlock_codes else "any",
        "fires": 0,
        "correct": 0,
        "total_seen": 0,
    } for r in agent.kb.all()}

    for h in history:
        diag = h.get("diagnosis")
        feedback = h.get("feedback")
        if not diag:
            continue
        fired = set(diag.explanation.contributing_rules or [])
        for rid in fired:
            if rid in by_rule:
                by_rule[rid]["fires"] += 1
                if feedback and feedback != "—":
                    by_rule[rid]["total_seen"] += 1
                    if feedback == diag.verdict.value:
                        by_rule[rid]["correct"] += 1

    out = []
    for row in by_rule.values():
        row["accuracy"] = (
            round(row["correct"] / row["total_seen"], 3) if row["total_seen"] > 0 else None
        )
        out.append(row)
    return out


def equipment_summaries(agent: InterlockAgent, history: Iterable[dict]) -> list:
    """Per-equipment activity summary: recent counts, last verdict, last seen."""
    summary = {eq.equipment_id: {
        "equipment_id": eq.equipment_id,
        "tool_type": eq.tool_type,
        "sensor_count": len(eq.sensor_specs),
        "total_events": 0,
        "genuine_count": 0,
        "nuisance_count": 0,
        "unknown_count": 0,
        "last_event_id": None,
        "last_verdict": None,
        "last_timestamp": None,
    } for eq in agent.registry.all()}

    for h in history:
        e = h["event"]
        d = h["diagnosis"]
        if e.equipment_id not in summary:
            continue
        s = summary[e.equipment_id]
        s["total_events"] += 1
        if d.verdict == Verdict.GENUINE:
            s["genuine_count"] += 1
        elif d.verdict == Verdict.NUISANCE:
            s["nuisance_count"] += 1
        else:
            s["unknown_count"] += 1
        if s["last_timestamp"] is None or e.timestamp > s["last_timestamp"]:
            s["last_timestamp"] = e.timestamp
            s["last_event_id"] = e.event_id
            s["last_verdict"] = d.verdict.value
    return list(summary.values())
