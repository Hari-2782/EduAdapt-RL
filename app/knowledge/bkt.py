"""Bayesian Knowledge Tracing (BKT) for topic-level mastery estimation."""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

TOPICS: tuple[str, ...] = ("arithmetic", "fractions", "algebra", "percentages")


@dataclass(frozen=True)
class BKTParams:
    """Standard 4-parameter BKT model for a single skill/topic."""

    p_init: float = 0.30
    p_transit: float = 0.15
    p_slip: float = 0.10
    p_guess: float = 0.20

    def __post_init__(self) -> None:
        for name in ("p_init", "p_transit", "p_slip", "p_guess"):
            val = getattr(self, name)
            if not math.isfinite(val) or not 0.0 <= val <= 1.0:
                raise ValueError(f"{name} must be finite and in [0, 1], got {val!r}")
        if self.p_slip + self.p_guess >= 1.0:
            raise ValueError("Must satisfy p_slip + p_guess < 1.0 for identifiability")


def update_bkt_mastery(p_known: float, correct: bool, params: BKTParams) -> float:
    """Compute exact BKT posterior + learning transition in ``[0, 1]``."""
    if not math.isfinite(p_known) or not 0.0 <= p_known <= 1.0:
        raise ValueError(f"p_known must be in [0, 1], got {p_known!r}")

    if correct:
        num = p_known * (1.0 - params.p_slip)
        den = num + (1.0 - p_known) * params.p_guess
    else:
        num = p_known * params.p_slip
        den = num + (1.0 - p_known) * (1.0 - params.p_guess)

    p_obs = num / den if den > 0.0 else p_known
    p_next = p_obs + (1.0 - p_obs) * params.p_transit
    return float(min(max(p_next, 0.0), 1.0))


class TopicKnowledgeModel:
    """Tracks independent BKT mastery probabilities across mathematics topics."""

    def __init__(
        self,
        topics: Sequence[str] = TOPICS,
        params: BKTParams | None = None,
    ) -> None:
        if not topics:
            raise ValueError("topics must be non-empty")
        self.topics = tuple(topics)
        self.params = params or BKTParams()
        self._mastery: dict[str, float] = {t: self.params.p_init for t in self.topics}

    def get(self, topic: str) -> float:
        if topic not in self._mastery:
            raise ValueError(f"Unknown topic {topic!r}. Valid: {self.topics}")
        return self._mastery[topic]

    def update(self, topic: str, correct: bool) -> float:
        current = self.get(topic)
        updated = update_bkt_mastery(current, correct, self.params)
        self._mastery[topic] = updated
        return updated

    def lowest_topic(self) -> str:
        """Return the topic with the lowest estimated mastery."""
        return min(self.topics, key=lambda t: self._mastery[t])

    def snapshot(self) -> dict[str, float]:
        return dict(self._mastery)
