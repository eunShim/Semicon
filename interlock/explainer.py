"""Natural-language explainer (XAI layer)."""

from __future__ import annotations

from .domain import Verdict, Explanation


class Explainer:
    def explain(self, event, equipment, verdict, confidence, rule_ids, devs, rule_lookup) -> Explanation:
        parts: list = []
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
            descs = [
                f"[{rid}] {rule_lookup[rid].description}"
                for rid in rule_ids
                if rid in rule_lookup
            ]
            if descs:
                parts.append("Rules fired: " + "; ".join(descs) + ".")

        parts.append(f"Confidence: {confidence:.1%}.")

        return Explanation(
            summary=" ".join(parts),
            contributing_rules=list(rule_ids),
            sensor_deviations=devs,
            confidence=confidence,
        )
