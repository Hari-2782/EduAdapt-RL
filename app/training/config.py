"""Experiment configuration loading and validation from YAML."""

from __future__ import annotations

from dataclasses import dataclass, field, fields
from pathlib import Path
from typing import Any

import yaml

from app.agent.dqn import DQNConfig
from app.rl.environment import EnvConfig


@dataclass(frozen=True)
class TrainingConfig:
    """Training loop and checkpointing settings."""

    num_episodes: int = 300
    eval_interval: int = 50
    eval_episodes: int = 15
    seed: int = 0
    eval_seed: int = 10_000
    output_dir: str = "experiments/default_run"

    def __post_init__(self) -> None:
        if self.num_episodes < 1:
            raise ValueError(f"num_episodes must be >= 1, got {self.num_episodes!r}")
        if self.eval_interval < 1:
            raise ValueError(f"eval_interval must be >= 1, got {self.eval_interval!r}")
        if self.eval_episodes < 1:
            raise ValueError(f"eval_episodes must be >= 1, got {self.eval_episodes!r}")
        if not isinstance(self.output_dir, str) or not self.output_dir.strip():
            raise ValueError("output_dir must be a non-empty string")


@dataclass(frozen=True)
class ExperimentConfig:
    """Complete Phase 3 experiment configuration."""

    env: EnvConfig = field(default_factory=EnvConfig)
    agent: DQNConfig = field(default_factory=DQNConfig)
    training: TrainingConfig = field(default_factory=TrainingConfig)


def _check_known_keys(section: str, raw: dict[str, Any], cls: type[Any]) -> None:
    allowed = {f.name for f in fields(cls)}
    unknown = set(raw) - allowed
    if unknown:
        raise ValueError(f"Unknown keys in '{section}': {sorted(unknown)}")


def load_experiment_config(path: str | Path) -> ExperimentConfig:
    """Load and validate an ``ExperimentConfig`` from a YAML file."""
    cfg_path = Path(path)
    if not cfg_path.is_file():
        raise FileNotFoundError(f"Config file not found: {cfg_path}")

    with cfg_path.open("r", encoding="utf-8") as fh:
        raw = yaml.safe_load(fh)

    if raw is None:
        return ExperimentConfig()
    if not isinstance(raw, dict):
        raise ValueError(f"Top-level YAML config must be a mapping, got {type(raw).__name__}")

    unknown_top = set(raw) - {"env", "agent", "training"}
    if unknown_top:
        raise ValueError(f"Unknown top-level config sections: {sorted(unknown_top)}")

    env_raw = dict(raw.get("env") or {})
    agent_raw = dict(raw.get("agent") or {})
    train_raw = dict(raw.get("training") or {})

    _check_known_keys("env", env_raw, EnvConfig)
    _check_known_keys("agent", agent_raw, DQNConfig)
    _check_known_keys("training", train_raw, TrainingConfig)

    if "profiles" in env_raw and isinstance(env_raw["profiles"], list):
        env_raw["profiles"] = tuple(env_raw["profiles"])
    if "hidden_dims" in agent_raw and isinstance(agent_raw["hidden_dims"], list):
        agent_raw["hidden_dims"] = tuple(agent_raw["hidden_dims"])

    return ExperimentConfig(
        env=EnvConfig(**env_raw),
        agent=DQNConfig(**agent_raw),
        training=TrainingConfig(**train_raw),
    )
