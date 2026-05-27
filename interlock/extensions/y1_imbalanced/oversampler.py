"""SMOTE-like synthetic minority oversampling for labeled InterlockEvents.

Real fab data: genuine interlocks are ~1-5%, nuisance dominates. Training a
classifier directly causes minority recall to collapse. We synthesize new
minority samples by interpolating sensor values between nearby real minority
events (analogous to SMOTE in feature space).
"""

from __future__ import annotations
import math
import random
from dataclasses import dataclass

from ...domain import InterlockEvent, SensorReading, Verdict


@dataclass
class OversampledDataset:
    events: list  # list of (event, verdict)
    original_count: dict
    synthetic_count: int


def _sensor_dict(event: InterlockEvent) -> dict:
    return {s.name: s.value for s in event.sensors}


def _distance(a: InterlockEvent, b: InterlockEvent) -> float:
    da, db = _sensor_dict(a), _sensor_dict(b)
    common = set(da) & set(db)
    if not common:
        return float("inf")
    return math.sqrt(sum((da[k] - db[k]) ** 2 for k in common))


def _interpolate(a: InterlockEvent, b: InterlockEvent, t: float, new_id: str) -> InterlockEvent:
    """Convex combination: t in [0, 1]. t=0 → a, t=1 → b."""
    da, db = _sensor_dict(a), _sensor_dict(b)
    new_sensors = []
    for s in a.sensors:
        if s.name in db:
            new_value = (1 - t) * da[s.name] + t * db[s.name]
            new_sensors.append(SensorReading(s.name, new_value, s.unit))
        else:
            new_sensors.append(s)
    return InterlockEvent(
        event_id=new_id,
        equipment_id=a.equipment_id,
        recipe_step=a.recipe_step,
        timestamp=(a.timestamp + b.timestamp) / 2,
        interlock_code=a.interlock_code,
        sensors=tuple(new_sensors),
    )


def smote_like_oversample(
    labeled: list,
    k_neighbors: int = 5,
    target_ratio: float = 1.0,
    seed: int = 0,
) -> OversampledDataset:
    """
    Oversample minority class to ~target_ratio × majority count.

    Args:
        labeled: list of (event, verdict)
        k_neighbors: number of nearest neighbors to interpolate with
        target_ratio: minority count / majority count after resampling
        seed: rng seed

    Returns:
        OversampledDataset with original + synthetic samples.
    """
    rng = random.Random(seed)
    by_class: dict = {}
    for ev, v in labeled:
        by_class.setdefault(v, []).append(ev)

    original_count = {v.value: len(items) for v, items in by_class.items()}
    if len(by_class) < 2:
        return OversampledDataset(events=list(labeled), original_count=original_count, synthetic_count=0)

    majority = max(by_class, key=lambda v: len(by_class[v]))
    minority_classes = [v for v in by_class if v != majority]

    out = list(labeled)
    synthetic = 0
    target = int(len(by_class[majority]) * target_ratio)

    for v in minority_classes:
        members = by_class[v]
        if len(members) < 2:
            continue
        needed = max(0, target - len(members))
        for i in range(needed):
            base = rng.choice(members)
            # K nearest minority neighbors
            others = [(o, _distance(base, o)) for o in members if o is not base]
            others.sort(key=lambda x: x[1])
            top_k = others[:max(1, min(k_neighbors, len(others)))]
            neighbor = rng.choice([o for o, _ in top_k])
            t = rng.random()
            new_ev = _interpolate(base, neighbor, t, new_id=f"{base.event_id}#synth{i}")
            out.append((new_ev, v))
            synthetic += 1

    return OversampledDataset(events=out, original_count=original_count, synthetic_count=synthetic)
