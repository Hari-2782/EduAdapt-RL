"""Synthetic student response simulator.

All data produced here is SYNTHETIC. Nothing is derived from real students.

Response model (IRT-like logistic), per attempt:
    p = g + (1 - g) * sigmoid(slope * (mastery + ability - b[action]))
where b[action] is the difficulty position on the mastery scale and g the guess floor.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from app.simulation.learning_dynamics import LearningDynamicsConfig, update_mastery
from app.simulation.student_profiles import StudentTraits

NUM_ACTIONS = 5


@dataclass(frozen=True)
class SimulatorConfig:
    difficulty_levels: tuple[float, ...] = (0.1, 0.3, 0.5, 0.7, 0.9)
    guess_probability: float = 0.05
    slope: float = 10.0
    max_attempts: int = 3
    base_time_seconds: tuple[float, ...] = (20.0, 30.0, 45.0, 60.0, 80.0)
    time_noise_sigma: float = 0.25
    base_disengagement_hazard: float = 0.005
    frustration_hazard: float = 0.08
    boredom_hazard: float = 0.05
    boredom_streak_threshold: int = 3
    boredom_probability_threshold: float = 0.9
    dynamics: LearningDynamicsConfig = field(default_factory=LearningDynamicsConfig)

    def __post_init__(self) -> None:
        levels = self.difficulty_levels
        if len(levels) != NUM_ACTIONS:
            raise ValueError(f"difficulty_levels must have length {NUM_ACTIONS}")
        if any(not math.isfinite(v) or not 0.0 <= v <= 1.0 for v in levels):
            raise ValueError("difficulty_levels must be finite and in [0, 1]")
        if any(b <= a for a, b in zip(levels, levels[1:], strict=False)):
            raise ValueError("difficulty_levels must be strictly increasing")
        if not 0.0 <= self.guess_probability < 0.5:
            raise ValueError("guess_probability must be in [0, 0.5)")
        if not math.isfinite(self.slope) or self.slope <= 0:
            raise ValueError("slope must be finite and > 0")
        if not isinstance(self.max_attempts, int) or self.max_attempts < 1:
            raise ValueError("max_attempts must be an integer >= 1")
        times = self.base_time_seconds
        if len(times) != NUM_ACTIONS or any(not math.isfinite(t) or t <= 0 for t in times):
            raise ValueError(f"base_time_seconds must be {NUM_ACTIONS} finite positive values")
        if not math.isfinite(self.time_noise_sigma) or self.time_noise_sigma < 0:
            raise ValueError("time_noise_sigma must be finite and >= 0")
        for name in ("base_disengagement_hazard", "frustration_hazard", "boredom_hazard"):
            value = getattr(self, name)
            if not math.isfinite(value) or value < 0:
                raise ValueError(f"{name} must be finite and >= 0")
        if self.base_disengagement_hazard > 1:
            raise ValueError("base_disengagement_hazard must be <= 1")
        if self.boredom_streak_threshold < 0:
            raise ValueError("boredom_streak_threshold must be >= 0")
        if not 0.0 <= self.boredom_probability_threshold <= 1.0:
            raise ValueError("boredom_probability_threshold must be in [0, 1]")


@dataclass(frozen=True)
class ExerciseOutcome:
    """Result of one synthetic exercise. Contains simulator-only ground truth."""

    action: int
    difficulty: float
    p_correct: float
    correct: bool
    attempts_used: int
    gave_up: bool
    response_time_seconds: float
    mastery_before: float
    mastery_after: float
    mastery_gain: float
    consecutive_incorrect: int
    easy_streak: int
    disengagement_probability: float
    disengaged: bool


def _sigmoid(x: float) -> float:
    if x >= 0:
        return 1.0 / (1.0 + math.exp(-x))
    e = math.exp(x)
    return e / (1.0 + e)


class StudentSimulator:
    """One synthetic student with hidden traits and evolving true mastery."""

    def __init__(
        self, traits: StudentTraits, config: SimulatorConfig, rng: np.random.Generator
    ) -> None:
        self._traits = traits
        self._config = config
        self._rng = rng
        self._mastery = float(traits.initial_mastery)
        self._consecutive_incorrect = 0
        self._easy_streak = 0

    @property
    def mastery(self) -> float:
        """True mastery (simulator-only ground truth)."""
        return self._mastery

    def _check_action(self, action: int) -> int:
        if isinstance(action, bool) or not isinstance(action, (int, np.integer)):
            raise ValueError(f"action must be an integer in [0, {NUM_ACTIONS - 1}]")
        if not 0 <= action < NUM_ACTIONS:
            raise ValueError(f"action must be in [0, {NUM_ACTIONS - 1}], got {action}")
        return int(action)

    def success_probability(self, action: int) -> float:
        a = self._check_action(action)
        cfg = self._config
        z = cfg.slope * (self._mastery + self._traits.ability - cfg.difficulty_levels[a])
        g = cfg.guess_probability
        return g + (1.0 - g) * _sigmoid(z)

    def respond(self, action: int) -> ExerciseOutcome:
        a = self._check_action(action)
        cfg, traits, rng = self._config, self._traits, self._rng
        p = self.success_probability(a)
        mastery_before = self._mastery

        correct = False
        gave_up = False
        attempts = 0
        total_time = 0.0
        for k in range(1, cfg.max_attempts + 1):
            attempts = k
            correct = bool(rng.random() < p)
            noise = rng.normal(0.0, cfg.time_noise_sigma) if cfg.time_noise_sigma > 0 else 0.0
            total_time += cfg.base_time_seconds[a] * traits.speed * math.exp(noise)
            if correct:
                break
            if k < cfg.max_attempts and not bool(rng.random() < traits.persistence):
                gave_up = True
                break

        if correct:
            self._consecutive_incorrect = 0
        else:
            self._consecutive_incorrect += 1
        if correct and p >= cfg.boredom_probability_threshold:
            self._easy_streak += 1
        else:
            self._easy_streak = 0

        self._mastery = update_mastery(
            mastery=mastery_before,
            difficulty=cfg.difficulty_levels[a],
            correct=correct,
            gave_up=gave_up,
            learning_rate=traits.learning_rate,
            consecutive_incorrect=self._consecutive_incorrect,
            frustration_tolerance=traits.frustration_tolerance,
            config=cfg.dynamics,
        )

        hazard = (
            cfg.base_disengagement_hazard
            + cfg.frustration_hazard
            * (1.0 - traits.persistence)
            * max(0, self._consecutive_incorrect - traits.frustration_tolerance)
            + cfg.boredom_hazard * max(0, self._easy_streak - cfg.boredom_streak_threshold)
        )
        hazard = float(min(max(hazard, 0.0), 1.0))
        disengaged = bool(rng.random() < hazard)

        return ExerciseOutcome(
            action=a,
            difficulty=cfg.difficulty_levels[a],
            p_correct=p,
            correct=correct,
            attempts_used=attempts,
            gave_up=gave_up,
            response_time_seconds=float(total_time),
            mastery_before=mastery_before,
            mastery_after=self._mastery,
            mastery_gain=self._mastery - mastery_before,
            consecutive_incorrect=self._consecutive_incorrect,
            easy_streak=self._easy_streak,
            disengagement_probability=hazard,
            disengaged=disengaged,
        )
