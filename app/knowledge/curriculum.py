"""Prerequisite graph and spaced-repetition retention modeling."""

from __future__ import annotations

import math
from dataclasses import dataclass, field

from app.knowledge.bkt import TOPICS, TopicKnowledgeModel

PREREQUISITES: dict[str, tuple[str, ...]] = {
    "arithmetic": (),
    "fractions": ("arithmetic",),
    "percentages": ("fractions", "arithmetic"),
    "algebra": ("arithmetic",),
}


def unmet_prerequisite(
    topic: str,
    knowledge: TopicKnowledgeModel,
    threshold: float = 0.50,
) -> str | None:
    """Return the weakest prerequisite below ``threshold``, or ``None`` if all are met."""
    if topic not in PREREQUISITES:
        raise ValueError(f"Unknown topic {topic!r}. Valid: {TOPICS}")
    weakest: tuple[str, float] | None = None
    for pre in PREREQUISITES[topic]:
        m = knowledge.get(pre)
        if m < threshold and (weakest is None or m < weakest[1]):
            weakest = (pre, m)
    return weakest[0] if weakest is not None else None


@dataclass
class TopicMemoryState:
    last_step: int = 0
    stability: float = 4.0
    review_count: int = 0


@dataclass
class SpacedRepetitionTracker:
    """Exponential forgetting-curve tracker for per-topic retention and review scheduling."""

    base_stability: float = 4.0
    retention_threshold: float = 0.70
    _states: dict[str, TopicMemoryState] = field(
        default_factory=lambda: {t: TopicMemoryState() for t in TOPICS}
    )

    def record_practice(self, topic: str, step: int, correct: bool) -> None:
        if topic not in self._states:
            raise ValueError(f"Unknown topic {topic!r}")
        st = self._states[topic]
        st.last_step = step
        st.review_count += 1
        if correct:
            st.stability = min(st.stability * 1.6, 50.0)
        else:
            st.stability = max(self.base_stability * 0.75, st.stability * 0.65)

    def retention(self, topic: str, current_step: int) -> float:
        if topic not in self._states:
            raise ValueError(f"Unknown topic {topic!r}")
        st = self._states[topic]
        if st.review_count == 0:
            return 1.0
        dt = max(0, current_step - st.last_step)
        return float(math.exp(-dt / max(st.stability, 1e-6)))

    def due_topics(self, current_step: int) -> list[str]:
        """Return practiced topics whose estimated retention fell below ``retention_threshold``."""
        return [
            t
            for t, st in self._states.items()
            if st.review_count > 0 and self.retention(t, current_step) < self.retention_threshold
        ]
