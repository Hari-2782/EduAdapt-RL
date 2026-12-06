"""Baseline policies for comparison against the DQN agent.

All baselines implement ``select_action(obs, evaluate=True) -> int`` using only the
agent-visible 6-feature observation (no hidden simulator state).
"""

from __future__ import annotations

from typing import Protocol

import numpy as np

from app.knowledge.bkt import BKTParams, update_bkt_mastery
from app.simulation.student_simulator import NUM_ACTIONS


class Policy(Protocol):
    """Minimal policy interface shared by baselines and ``DQNAgent``."""

    def select_action(self, obs: np.ndarray, *, evaluate: bool = True) -> int: ...


class RandomPolicy:
    """Uniformly samples one of the discrete difficulty levels."""

    def __init__(self, action_dim: int = NUM_ACTIONS, seed: int = 0) -> None:
        if action_dim < 1:
            raise ValueError(f"action_dim must be >= 1, got {action_dim!r}")
        self.action_dim = action_dim
        self._rng = np.random.default_rng(seed)

    def select_action(self, obs: np.ndarray, *, evaluate: bool = True) -> int:
        return int(self._rng.integers(0, self.action_dim))


class FixedDifficultyPolicy:
    """Always recommends the same difficulty action."""

    def __init__(self, action: int) -> None:
        if isinstance(action, bool) or not isinstance(action, int) or not 0 <= action < NUM_ACTIONS:
            raise ValueError(f"action must be an integer in [0, {NUM_ACTIONS - 1}], got {action!r}")
        self.action = action

    def select_action(self, obs: np.ndarray, *, evaluate: bool = True) -> int:
        return self.action


class RuleBasedAdaptivePolicy:
    """Transparent heuristic baseline using observable mastery, accuracy, and failure streak.

    Observation indices (from ``OBSERVATION_FEATURES``):
    - 0: ``estimated_mastery`` in [0, 1]
    - 1: ``recent_accuracy`` in [0, 1]
    - 4: ``consecutive_incorrect`` normalized by cap (default cap=5)
    """

    def __init__(
        self,
        difficulty_levels: tuple[float, ...] = (0.1, 0.3, 0.5, 0.7, 0.9),
        target_gap: float = 0.08,
        step_down_accuracy: float = 0.4,
        step_up_accuracy: float = 0.85,
        failure_streak_norm_threshold: float = 0.4,
    ) -> None:
        self.difficulty_levels = difficulty_levels
        self.target_gap = target_gap
        self.step_down_accuracy = step_down_accuracy
        self.step_up_accuracy = step_up_accuracy
        self.failure_streak_norm_threshold = failure_streak_norm_threshold

    def select_action(self, obs: np.ndarray, *, evaluate: bool = True) -> int:
        est_mastery = float(obs[0])
        recent_acc = float(obs[1])
        consec_incorrect_norm = float(obs[4])

        target_diff = est_mastery + self.target_gap
        best_action = min(
            range(len(self.difficulty_levels)),
            key=lambda i: abs(self.difficulty_levels[i] - target_diff),
        )

        if (
            consec_incorrect_norm >= self.failure_streak_norm_threshold
            or recent_acc < self.step_down_accuracy
        ):
            best_action = max(0, best_action - 1)
        elif recent_acc >= self.step_up_accuracy and consec_incorrect_norm == 0.0:
            best_action = min(len(self.difficulty_levels) - 1, best_action + 1)

        return int(best_action)


class BKTAdaptivePolicy:
    """BKT-driven baseline that infers mastery from observable outcomes."""

    def __init__(
        self,
        params: BKTParams | None = None,
        difficulty_levels: tuple[float, ...] = (0.1, 0.3, 0.5, 0.7, 0.9),
        target_gap: float = 0.08,
    ) -> None:
        self.params = params or BKTParams()
        self.difficulty_levels = difficulty_levels
        self.target_gap = target_gap
        self._mastery = self.params.p_init

    def select_action(self, obs: np.ndarray, *, evaluate: bool = True) -> int:
        # obs[2] == 0.0 on the reset step before any answer has been observed.
        if float(obs[2]) == 0.0 and float(obs[3]) == 0.5:
            self._mastery = self.params.p_init
        else:
            last_correct = float(obs[4]) == 0.0
            self._mastery = update_bkt_mastery(self._mastery, last_correct, self.params)

        target_diff = self._mastery + self.target_gap
        return int(
            min(
                range(len(self.difficulty_levels)),
                key=lambda i: abs(self.difficulty_levels[i] - target_diff),
            )
        )
