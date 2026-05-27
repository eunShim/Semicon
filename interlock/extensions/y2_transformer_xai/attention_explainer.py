"""Translate attention weights into XAI output."""

from __future__ import annotations


class AttentionExplainer:
    """Wraps an AttentionClassifier to produce sensor-importance rankings."""

    def __init__(self, attention_classifier):
        self.clf = attention_classifier

    def per_sensor_importance(self) -> list:
        """Returns [(sensor, importance, rank), ...] sorted by importance."""
        attn = self.clf.last_attention
        ranked = sorted(attn.items(), key=lambda kv: kv[1], reverse=True)
        return [(name, round(w, 4), i + 1) for i, (name, w) in enumerate(ranked)]

    def top_contributors(self, k: int = 3) -> list:
        return self.per_sensor_importance()[:k]

    def explain_text(self) -> str:
        top = self.top_contributors(k=3)
        if not top:
            return "(no attention computed)"
        parts = [f"{n} (attn={w:.1%})" for n, w, _ in top]
        return "Attention focus: " + ", ".join(parts)
