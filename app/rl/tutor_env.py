"""v2.0 Pedagogical Gymnasium Environment with BKT state, prerequisites, and retention.

Action space (Discrete(6)):
    0: easier_question
    1: same_difficulty
    2: harder_question
    3: show_hint (easier/same problem with scaffolding boost, small help cost)
    4: show_worked_example (guided practice, no failure risk, higher help cost)
    5: review_prerequisite (targets weakest prerequisite / spaced-repetition due topic)
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from typing import Any

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from app.knowledge.bkt import TOPICS, TopicKnowledgeModel
from app.knowledge.curriculum import PREREQUISITES, SpacedRepetitionTracker, unmet_prerequisite
from app.rl.reward import RewardConfig, compute_reward
from app.simulation.student_profiles import get_profile, sample_traits
from app.simulation.student_simulator import NUM_ACTIONS, SimulatorConfig, StudentSimulator

PEDAGOGICAL_ACTIONS: tuple[str, ...] = (
    "easier_question",
    "same_difficulty",
    "harder_question",
    "show_hint",
    "show_worked_example",
    "review_prerequisite",
)

TUTOR_OBS_FEATURES: tuple[str, ...] = (
    "active_bkt_mastery",
    "min_prereq_mastery",
    "retention_score",
    "recent_accuracy",
    "normalized_difficulty",
    "consecutive_incorrect",
    "hint_rate",
    "normalized_response_time",
)


@dataclass(frozen=True)
class TutorEnvConfig:
    max_steps: int = 30
    profiles: tuple[str, ...] = ("beginner", "intermediate", "advanced")
    accuracy_window: int = 5
    consecutive_incorrect_cap: int = 5
    max_response_time_seconds: float = 300.0
    w_retention: float = 0.15
    w_help_dependency: float = 0.15
    simulator: SimulatorConfig = field(default_factory=SimulatorConfig)
    reward: RewardConfig = field(default_factory=RewardConfig)


class TutorEnv(gym.Env):
    """Pedagogical RL environment combining BKT, prerequisites, retention, and help cost."""

    metadata = {"render_modes": []}

    def __init__(
        self, config: TutorEnvConfig | None = None, render_mode: str | None = None
    ) -> None:
        super().__init__()
        self.config = config or TutorEnvConfig()
        self.render_mode = render_mode
        self.action_space = spaces.Discrete(len(PEDAGOGICAL_ACTIONS))
        self.observation_space = spaces.Box(
            low=0.0, high=1.0, shape=(len(TUTOR_OBS_FEATURES),), dtype=np.float32
        )
        self._sims: dict[str, StudentSimulator] = {}
        self._knowledge = TopicKnowledgeModel()
        self._retention = SpacedRepetitionTracker()
        self._active_topic = TOPICS[0]
        self._difficulty = 2
        self._outcomes: deque[int] = deque(maxlen=self.config.accuracy_window)
        self._hints_used = 0
        self._steps = 0
        self._last_time = 0.0
        self._consec_incorrect = 0
        self._done = True
        self._started = False

    def _get_obs(self) -> np.ndarray:
        cfg = self.config
        bkt = self._knowledge.get(self._active_topic)
        prereqs = PREREQUISITES[self._active_topic]
        min_pre = min((self._knowledge.get(p) for p in prereqs), default=1.0)
        ret = self._retention.retention(self._active_topic, self._steps)
        acc = sum(self._outcomes) / len(self._outcomes) if self._outcomes else 0.5
        hint_rate = (self._hints_used / self._steps) if self._steps > 0 else 0.0
        obs = np.array(
            [
                bkt,
                min_pre,
                ret,
                acc,
                self._difficulty / (NUM_ACTIONS - 1),
                min(self._consec_incorrect, cfg.consecutive_incorrect_cap)
                / cfg.consecutive_incorrect_cap,
                min(hint_rate, 1.0),
                min(self._last_time / cfg.max_response_time_seconds, 1.0),
            ],
            dtype=np.float64,
        )
        return np.clip(obs, 0.0, 1.0).astype(np.float32)

    def reset(
        self, *, seed: int | None = None, options: dict[str, Any] | None = None
    ) -> tuple[np.ndarray, dict[str, Any]]:
        super().reset(seed=seed)
        cfg = self.config
        name = (options or {}).get("profile") or cfg.profiles[
            int(self.np_random.integers(len(cfg.profiles)))
        ]
        profile = get_profile(name)
        self._sims = {
            t: StudentSimulator(
                sample_traits(profile, self.np_random), cfg.simulator, self.np_random
            )
            for t in TOPICS
        }
        self._knowledge = TopicKnowledgeModel()
        self._retention = SpacedRepetitionTracker()
        self._active_topic = TOPICS[int(self.np_random.integers(len(TOPICS)))]
        self._difficulty = 2
        self._outcomes = deque(maxlen=cfg.accuracy_window)
        self._hints_used = 0
        self._steps = 0
        self._last_time = 0.0
        self._consec_incorrect = 0
        self._done = False
        self._started = True
        return self._get_obs(), {
            "profile": profile.name,
            "topic": self._active_topic,
            "synthetic": True,
        }

    def step(self, action: Any) -> tuple[np.ndarray, float, bool, bool, dict[str, Any]]:
        if not self._started:
            raise RuntimeError("step() called before reset()")
        if self._done:
            raise RuntimeError("step() called after episode ended")
        if (
            isinstance(action, (bool, np.bool_))
            or not isinstance(action, (int, np.integer))
            or not self.action_space.contains(action)
        ):
            raise ValueError(f"Invalid action {action!r}")

        a = int(action)
        help_cost = 0.0
        if a == 0:
            self._difficulty = max(0, self._difficulty - 1)
        elif a == 2:
            self._difficulty = min(NUM_ACTIONS - 1, self._difficulty + 1)
        elif a == 3:
            self._hints_used += 1
            help_cost = self.config.w_help_dependency * 0.5
        elif a == 4:
            self._hints_used += 1
            help_cost = self.config.w_help_dependency
            self._difficulty = max(0, self._difficulty - 1)
        elif a == 5:
            pre = unmet_prerequisite(self._active_topic, self._knowledge, threshold=0.6)
            due = self._retention.due_topics(self._steps)
            self._active_topic = pre or (due[0] if due else self._knowledge.lowest_topic())
            self._difficulty = max(0, self._difficulty - 1)

        sim = self._sims[self._active_topic]
        outcome = sim.respond(self._difficulty)
        self._knowledge.update(self._active_topic, outcome.correct)
        self._retention.record_practice(self._active_topic, self._steps + 1, outcome.correct)

        self._outcomes.append(int(outcome.correct))
        self._last_time = outcome.response_time_seconds
        self._consec_incorrect = outcome.consecutive_incorrect
        self._steps += 1

        base = compute_reward(
            mastery_gain=outcome.mastery_gain,
            p_correct=outcome.p_correct,
            correct=outcome.correct,
            consecutive_incorrect=outcome.consecutive_incorrect,
            disengaged=outcome.disengaged,
            config=self.config.reward,
        )
        mean_ret = float(np.mean([self._retention.retention(t, self._steps) for t in TOPICS]))
        ret_bonus = self.config.w_retention * mean_ret
        total_reward = base.total + ret_bonus - help_cost

        terminated = bool(outcome.disengaged)
        truncated = bool(self._steps >= self.config.max_steps and not terminated)
        self._done = terminated or truncated

        if a != 5 and outcome.correct and self._knowledge.get(self._active_topic) > 0.75:
            self._active_topic = self._knowledge.lowest_topic()

        return (
            self._get_obs(),
            float(total_reward),
            terminated,
            truncated,
            {
                "step": self._steps,
                "topic": self._active_topic,
                "pedagogical_action": PEDAGOGICAL_ACTIONS[a],
                "correct": outcome.correct,
                "mean_retention": mean_ret,
                "help_cost": help_cost,
                "synthetic": True,
            },
        )
