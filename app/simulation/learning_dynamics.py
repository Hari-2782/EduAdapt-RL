"""Bounded mastery learning dynamics (pure functions, no randomness).

ASSUMPTIONS (experimental, NOT validated educational science):
* Mastery m lives in [0, 1].
* Learning is largest when exercise difficulty is slightly above mastery
  (a "zone of proximal development" bump, Gaussian in the gap c = difficulty - m).
* Gains shrink as m -> 1 via the (1 - m) factor, so m cannot exceed 1.
* Correct answers teach most; wrong-but-persisting attempts teach a little
  (productive struggle); giving up teaches nothing.
* Failing more than the student's tolerance in a row erodes mastery slightly.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class LearningDynamicsConfig:
    target_gap: float = 0.1
    zpd_width: float = 0.12
    correct_factor: float = 1.0
    struggle_factor: float = 0.3
    gave_up_factor: float = 0.0
    frustration_decay: float = 0.02

    def __post_init__(self) -> None:
        for name in (
            "target_gap",
            "zpd_width",
            "correct_factor",
            "struggle_factor",
            "gave_up_factor",
            "frustration_decay",
        ):
            if not math.isfinite(getattr(self, name)):
                raise ValueError(f"{name} must be finite")
        if self.zpd_width <= 0:
            raise ValueError("zpd_width must be > 0")
        for name in ("correct_factor", "struggle_factor", "gave_up_factor"):
            if not 0.0 <= getattr(self, name) <= 1.0:
                raise ValueError(f"{name} must be in [0, 1]")
        if not 0.0 <= self.frustration_decay <= 0.2:
            raise ValueError("frustration_decay must be in [0, 0.2]")


def zpd_weight(gap: float, target_gap: float, width: float) -> float:
    """Gaussian productive-challenge weight: exp(-(gap - target)^2 / (2 width^2))."""
    return math.exp(-((gap - target_gap) ** 2) / (2.0 * width**2))


def update_mastery(
    mastery: float,
    difficulty: float,
    correct: bool,
    gave_up: bool,
    learning_rate: float,
    consecutive_incorrect: int,
    frustration_tolerance: int,
    config: LearningDynamicsConfig,
) -> float:
    """Return the new mastery in [0, 1].

    gain  = lr * (1 - m) * zpd(difficulty - m) * phi
    decay = frustration_decay * m   if consecutive_incorrect > frustration_tolerance
    m'    = clip(m + gain - decay, 0, 1)
    """
    if not 0.0 <= mastery <= 1.0:
        raise ValueError(f"mastery must be in [0, 1], got {mastery}")
    if not 0.0 <= difficulty <= 1.0:
        raise ValueError(f"difficulty must be in [0, 1], got {difficulty}")
    if correct:
        phi = config.correct_factor
    elif gave_up:
        phi = config.gave_up_factor
    else:
        phi = config.struggle_factor
    weight = zpd_weight(difficulty - mastery, config.target_gap, config.zpd_width)
    gain = learning_rate * (1.0 - mastery) * weight * phi
    decay = (
        config.frustration_decay * mastery if consecutive_incorrect > frustration_tolerance else 0.0
    )
    return float(np.clip(mastery + gain - decay, 0.0, 1.0))
