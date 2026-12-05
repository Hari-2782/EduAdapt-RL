"""Gymnasium environment: one synthetic student learning session.

Observation (Box(0, 1, (6,), float32)) is intentionally incomplete: hidden traits and true
mastery are NOT exposed, so the task is a partially observable decision problem (POMDP).
Simulator-only ground truth is placed in ``info["eval"]`` and must never be fed to the agent.
"""

from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass, field
from typing import Any

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from app.rl.reward import RewardConfig, compute_reward
from app.simulation.student_profiles import (
    PROFILE_PRESETS,
    StudentProfile,
    get_profile,
    sample_traits,
)
from app.simulation.student_simulator import NUM_ACTIONS, SimulatorConfig, StudentSimulator

OBSERVATION_FEATURES = (
    "estimated_mastery",
    "recent_accuracy",
    "normalized_response_time",
    "previous_difficulty",
    "consecutive_incorrect",
    "previous_attempts",
)


@dataclass(frozen=True)
class EnvConfig:
    max_steps: int = 30
    profiles: tuple[str, ...] = ("beginner", "intermediate", "advanced")
    accuracy_window: int = 5
    consecutive_incorrect_cap: int = 5
    max_response_time_seconds: float = 300.0
    elo_learning_rate: float = 0.08
    initial_mastery_estimate: float = 0.5
    simulator: SimulatorConfig = field(default_factory=SimulatorConfig)
    reward: RewardConfig = field(default_factory=RewardConfig)

    def __post_init__(self) -> None:
        if not isinstance(self.max_steps, int) or self.max_steps < 1:
            raise ValueError("max_steps must be an integer >= 1")
        if not self.profiles:
            raise ValueError("profiles must be non-empty")
        for name in self.profiles:
            if name not in PROFILE_PRESETS:
                raise ValueError(f"Unknown profile {name!r}. Valid: {sorted(PROFILE_PRESETS)}")
        if self.accuracy_window < 1:
            raise ValueError("accuracy_window must be >= 1")
        if self.consecutive_incorrect_cap < 1:
            raise ValueError("consecutive_incorrect_cap must be >= 1")
        if not math.isfinite(self.max_response_time_seconds) or self.max_response_time_seconds <= 0:
            raise ValueError("max_response_time_seconds must be finite and > 0")
        if not 0.0 < self.elo_learning_rate <= 1.0:
            raise ValueError("elo_learning_rate must be in (0, 1]")
        if not 0.0 <= self.initial_mastery_estimate <= 1.0:
            raise ValueError("initial_mastery_estimate must be in [0, 1]")


def _sigmoid(x: float) -> float:
    if x >= 0:
        return 1.0 / (1.0 + math.exp(-x))
    e = math.exp(x)
    return e / (1.0 + e)


class EduAdaptEnv(gym.Env):
    """Adaptive difficulty recommendation over one synthetic student session.

    Actions: Discrete(5) = very easy .. very hard.
    Termination: simulated disengagement. Truncation: ``max_steps`` time limit.
    """

    metadata = {"render_modes": []}

    def __init__(self, config: EnvConfig | None = None, render_mode: str | None = None) -> None:
        super().__init__()
        self.config = config or EnvConfig()
        self.render_mode = render_mode
        self.action_space = spaces.Discrete(NUM_ACTIONS)
        self.observation_space = spaces.Box(
            low=0.0, high=1.0, shape=(len(OBSERVATION_FEATURES),), dtype=np.float32
        )
        self._sim: StudentSimulator | None = None
        self._profile_name = ""
        self._done = True
        self._started = False
        self._steps = 0
        self._est_mastery = self.config.initial_mastery_estimate
        self._outcomes: deque[int] = deque(maxlen=self.config.accuracy_window)
        self._last_time = 0.0
        self._prev_difficulty = 0.5
        self._consecutive_incorrect = 0
        self._prev_attempts = 0

    def _get_obs(self) -> np.ndarray:
        cfg = self.config
        acc = sum(self._outcomes) / len(self._outcomes) if self._outcomes else 0.5
        k = cfg.simulator.max_attempts
        attempts = (
            (self._prev_attempts - 1) / (k - 1) if (k > 1 and self._prev_attempts > 0) else 0.0
        )
        obs = np.array(
            [
                self._est_mastery,
                acc,
                min(self._last_time / cfg.max_response_time_seconds, 1.0),
                self._prev_difficulty,
                min(self._consecutive_incorrect, cfg.consecutive_incorrect_cap)
                / cfg.consecutive_incorrect_cap,
                attempts,
            ],
            dtype=np.float64,
        )
        return np.clip(obs, 0.0, 1.0).astype(np.float32)

    def reset(
        self, *, seed: int | None = None, options: dict[str, Any] | None = None
    ) -> tuple[np.ndarray, dict[str, Any]]:
        super().reset(seed=seed)
        cfg = self.config
        requested = (options or {}).get("profile")
        if isinstance(requested, StudentProfile):
            profile = requested
        elif requested is not None:
            profile = get_profile(requested)
        else:
            idx = int(self.np_random.integers(len(cfg.profiles)))
            profile = get_profile(cfg.profiles[idx])
        traits = sample_traits(profile, self.np_random)
        self._sim = StudentSimulator(traits, cfg.simulator, self.np_random)
        self._profile_name = profile.name
        self._est_mastery = cfg.initial_mastery_estimate
        self._outcomes = deque(maxlen=cfg.accuracy_window)
        self._last_time = 0.0
        self._prev_difficulty = 0.5
        self._consecutive_incorrect = 0
        self._prev_attempts = 0
        self._steps = 0
        self._done = False
        self._started = True
        info = {
            "profile": profile.name,
            "step": 0,
            "synthetic": True,
            "eval": {"true_mastery": self._sim.mastery},
        }
        return self._get_obs(), info

    def step(self, action: Any) -> tuple[np.ndarray, float, bool, bool, dict[str, Any]]:
        if not self._started or self._sim is None:
            raise RuntimeError("step() called before reset()")
        if self._done:
            raise RuntimeError("step() called after episode ended; call reset()")
        if (
            isinstance(action, (bool, np.bool_))
            or not isinstance(action, (int, np.integer))
            or not self.action_space.contains(action)
        ):
            raise ValueError(
                f"Invalid action {action!r}; expected integer in [0, {NUM_ACTIONS - 1}]"
            )
        a = int(action)

        sim_cfg = self.config.simulator
        outcome = self._sim.respond(a)

        # Observable-only mastery estimate (Elo-style), using population parameters.
        g = sim_cfg.guess_probability
        p_hat = g + (1 - g) * _sigmoid(
            sim_cfg.slope * (self._est_mastery - sim_cfg.difficulty_levels[a])
        )
        self._est_mastery = float(
            np.clip(
                self._est_mastery
                + self.config.elo_learning_rate * (float(outcome.correct) - p_hat),
                0.0,
                1.0,
            )
        )
        self._outcomes.append(int(outcome.correct))
        self._last_time = outcome.response_time_seconds
        self._prev_difficulty = a / (NUM_ACTIONS - 1)
        self._consecutive_incorrect = outcome.consecutive_incorrect
        self._prev_attempts = outcome.attempts_used

        breakdown = compute_reward(
            mastery_gain=outcome.mastery_gain,
            p_correct=outcome.p_correct,
            correct=outcome.correct,
            consecutive_incorrect=outcome.consecutive_incorrect,
            disengaged=outcome.disengaged,
            config=self.config.reward,
        )
        self._steps += 1
        terminated = bool(outcome.disengaged)
        truncated = bool(self._steps >= self.config.max_steps and not terminated)
        self._done = terminated or truncated

        info = {
            "step": self._steps,
            "profile": self._profile_name,
            "synthetic": True,
            "action": a,
            "difficulty": outcome.difficulty,
            "correct": outcome.correct,
            "attempts_used": outcome.attempts_used,
            "gave_up": outcome.gave_up,
            "response_time_seconds": outcome.response_time_seconds,
            "reward_components": breakdown.as_dict(),
            # Simulator-only ground truth; never feed to the agent.
            "eval": {
                "true_mastery": outcome.mastery_after,
                "mastery_gain": outcome.mastery_gain,
                "p_correct": outcome.p_correct,
            },
        }
        return self._get_obs(), float(breakdown.total), terminated, truncated, info
