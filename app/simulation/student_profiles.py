"""Synthetic student profiles and hidden traits.

All students are SYNTHETIC. Traits are hidden simulator variables and must never be
placed in the agent's observation.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from types import MappingProxyType

import numpy as np


def _check_finite(name: str, value: float) -> None:
    if isinstance(value, bool) or not isinstance(value, (int, float, np.integer, np.floating)):
        raise ValueError(f"{name} must be a real number, got {value!r}")
    if not math.isfinite(value):
        raise ValueError(f"{name} must be finite, got {value!r}")


@dataclass(frozen=True)
class ParameterRange:
    """Closed interval ``[low, high]`` from which a trait is sampled uniformly."""

    low: float
    high: float

    def __post_init__(self) -> None:
        _check_finite("low", self.low)
        _check_finite("high", self.high)
        if self.low > self.high:
            raise ValueError(f"low ({self.low}) must be <= high ({self.high})")

    def sample(self, rng: np.random.Generator) -> float:
        if self.low == self.high:
            return float(self.low)
        return float(rng.uniform(self.low, self.high))


@dataclass(frozen=True)
class StudentTraits:
    """Concrete hidden characteristics of one synthetic student.

    initial_mastery: starting topic mastery in [0, 1].
    ability: fixed latent skill offset added to mastery in the response model, [-0.5, 0.5].
    learning_rate: scales mastery gains, (0, 0.5].
    speed: multiplier on response time (>1 is slower), > 0.
    persistence: probability of retrying after a wrong attempt, [0, 1].
    frustration_tolerance: consecutive failures tolerated before frustration effects (>= 1).
    """

    initial_mastery: float
    ability: float
    learning_rate: float
    speed: float
    persistence: float
    frustration_tolerance: int

    def __post_init__(self) -> None:
        for name in ("initial_mastery", "ability", "learning_rate", "speed", "persistence"):
            _check_finite(name, getattr(self, name))
        if not 0.0 <= self.initial_mastery <= 1.0:
            raise ValueError("initial_mastery must be in [0, 1]")
        if not -0.5 <= self.ability <= 0.5:
            raise ValueError("ability must be in [-0.5, 0.5]")
        if not 0.0 < self.learning_rate <= 0.5:
            raise ValueError("learning_rate must be in (0, 0.5]")
        if self.speed <= 0.0:
            raise ValueError("speed must be > 0")
        if not 0.0 <= self.persistence <= 1.0:
            raise ValueError("persistence must be in [0, 1]")
        if (
            isinstance(self.frustration_tolerance, bool)
            or not isinstance(self.frustration_tolerance, (int, np.integer))
            or self.frustration_tolerance < 1
        ):
            raise ValueError("frustration_tolerance must be an integer >= 1")


@dataclass(frozen=True)
class StudentProfile:
    """A population of students: a range per trait, sampled at each episode reset."""

    name: str
    initial_mastery: ParameterRange
    ability: ParameterRange
    learning_rate: ParameterRange
    speed: ParameterRange
    persistence: ParameterRange
    frustration_tolerance: int

    def __post_init__(self) -> None:
        if not isinstance(self.name, str) or not self.name.strip():
            raise ValueError("name must be a non-empty string")
        # Validate range bounds against the same legal intervals as StudentTraits.
        StudentTraits(
            initial_mastery=self.initial_mastery.low,
            ability=self.ability.low,
            learning_rate=self.learning_rate.low,
            speed=self.speed.low,
            persistence=self.persistence.low,
            frustration_tolerance=self.frustration_tolerance,
        )
        StudentTraits(
            initial_mastery=self.initial_mastery.high,
            ability=self.ability.high,
            learning_rate=self.learning_rate.high,
            speed=self.speed.high,
            persistence=self.persistence.high,
            frustration_tolerance=self.frustration_tolerance,
        )


def sample_traits(profile: StudentProfile, rng: np.random.Generator) -> StudentTraits:
    """Draw traits in a fixed order (mastery, ability, learning rate, speed, persistence)."""
    return StudentTraits(
        initial_mastery=profile.initial_mastery.sample(rng),
        ability=profile.ability.sample(rng),
        learning_rate=profile.learning_rate.sample(rng),
        speed=profile.speed.sample(rng),
        persistence=profile.persistence.sample(rng),
        frustration_tolerance=profile.frustration_tolerance,
    )


PROFILE_PRESETS = MappingProxyType(
    {
        "beginner": StudentProfile(
            name="beginner",
            initial_mastery=ParameterRange(0.05, 0.20),
            ability=ParameterRange(-0.15, 0.0),
            learning_rate=ParameterRange(0.06, 0.12),
            speed=ParameterRange(1.2, 1.6),
            persistence=ParameterRange(0.3, 0.6),
            frustration_tolerance=2,
        ),
        "intermediate": StudentProfile(
            name="intermediate",
            initial_mastery=ParameterRange(0.30, 0.50),
            ability=ParameterRange(-0.05, 0.05),
            learning_rate=ParameterRange(0.08, 0.15),
            speed=ParameterRange(0.9, 1.2),
            persistence=ParameterRange(0.5, 0.8),
            frustration_tolerance=3,
        ),
        "advanced": StudentProfile(
            name="advanced",
            initial_mastery=ParameterRange(0.60, 0.80),
            ability=ParameterRange(0.0, 0.15),
            learning_rate=ParameterRange(0.10, 0.20),
            speed=ParameterRange(0.6, 0.9),
            persistence=ParameterRange(0.7, 0.95),
            frustration_tolerance=4,
        ),
    }
)


def get_profile(name: str) -> StudentProfile:
    """Return a preset profile by name or raise ValueError listing valid names."""
    try:
        return PROFILE_PRESETS[name]
    except (KeyError, TypeError):
        raise ValueError(
            f"Unknown profile {name!r}. Valid profiles: {sorted(PROFILE_PRESETS)}"
        ) from None
