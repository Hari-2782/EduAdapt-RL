"""PyTorch Deep Q-Network (DQN) agent, Bellman update, and checkpointing."""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from app.agent.q_network import QNetwork
from app.agent.replay_buffer import ReplayBuffer


@dataclass(frozen=True)
class DQNConfig:
    """Validated hyperparameters for the Phase 2 DQN agent."""

    obs_dim: int = 6
    action_dim: int = 5
    hidden_dims: tuple[int, ...] = (64, 64)
    gamma: float = 0.99
    learning_rate: float = 1e-3
    batch_size: int = 64
    buffer_capacity: int = 10_000
    min_replay_size: int = 256
    target_update_interval: int = 200
    epsilon_start: float = 1.0
    epsilon_end: float = 0.05
    epsilon_decay_steps: int = 2_000
    max_grad_norm: float | None = 10.0
    use_double_dqn: bool = False
    seed: int = 0
    device: str = "cpu"

    def __post_init__(self) -> None:
        if not 0.0 <= self.gamma <= 1.0 or not math.isfinite(self.gamma):
            raise ValueError(f"gamma must be in [0, 1], got {self.gamma!r}")
        if not math.isfinite(self.learning_rate) or self.learning_rate <= 0.0:
            raise ValueError(f"learning_rate must be finite and > 0, got {self.learning_rate!r}")
        if self.batch_size < 1:
            raise ValueError(f"batch_size must be >= 1, got {self.batch_size!r}")
        if self.buffer_capacity < self.batch_size:
            raise ValueError("buffer_capacity must be >= batch_size")
        if self.min_replay_size < self.batch_size or self.min_replay_size > self.buffer_capacity:
            raise ValueError("min_replay_size must be in [batch_size, buffer_capacity]")
        if self.target_update_interval < 1:
            raise ValueError("target_update_interval must be >= 1")
        if not 0.0 <= self.epsilon_end <= self.epsilon_start <= 1.0:
            raise ValueError("Must satisfy 0 <= epsilon_end <= epsilon_start <= 1")
        if self.epsilon_decay_steps < 1:
            raise ValueError("epsilon_decay_steps must be >= 1")
        if self.max_grad_norm is not None and (
            not math.isfinite(self.max_grad_norm) or self.max_grad_norm <= 0.0
        ):
            raise ValueError("max_grad_norm must be None or finite > 0")


@dataclass(frozen=True)
class EpisodeMetrics:
    """Summary of one training episode."""

    episode: int
    steps: int
    total_reward: float
    terminated: bool
    truncated: bool
    mean_loss: float | None
    epsilon: float


def linear_epsilon(step: int, start: float, end: float, decay_steps: int) -> float:
    """Linearly anneal epsilon from ``start`` to ``end`` over ``decay_steps``."""
    fraction = min(max(step, 0) / decay_steps, 1.0)
    return float(start + fraction * (end - start))


def compute_bellman_targets(
    rewards: torch.Tensor,
    next_q_values: torch.Tensor,
    terminateds: torch.Tensor,
    gamma: float,
    next_q_online: torch.Tensor | None = None,
) -> torch.Tensor:
    """Compute 1-step TD targets for DQN or Double DQN.

    Uses ``terminateds`` (genuine disengagement) rather than ``terminated or truncated`` so
    that episodes ending at ``max_steps`` still bootstrap future value.
    When ``next_q_online`` is provided, uses Double DQN (online argmax, target evaluation).
    """
    if next_q_online is not None:
        best_actions = next_q_online.argmax(dim=1, keepdim=True)
        max_next_q = next_q_values.gather(1, best_actions).squeeze(1)
    else:
        max_next_q = next_q_values.max(dim=1).values
    return rewards + gamma * (1.0 - terminateds) * max_next_q


class DQNAgent:
    """Deep Q-Network agent with replay buffer, target network, and epsilon-greedy policy."""

    def __init__(self, config: DQNConfig | None = None) -> None:
        self.config = config or DQNConfig()
        cfg = self.config
        self.device = torch.device(cfg.device)
        self._rng = np.random.default_rng(cfg.seed)

        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(cfg.seed)
            self.q_net = QNetwork(cfg.obs_dim, cfg.action_dim, cfg.hidden_dims).to(self.device)
            self.target_net = QNetwork(cfg.obs_dim, cfg.action_dim, cfg.hidden_dims).to(self.device)

        self.sync_target_network()
        self.target_net.eval()
        for param in self.target_net.parameters():
            param.requires_grad_(False)

        self.optimizer = torch.optim.Adam(self.q_net.parameters(), lr=cfg.learning_rate)
        self.replay_buffer = ReplayBuffer(cfg.buffer_capacity, cfg.obs_dim)
        self.env_steps = 0
        self.grad_steps = 0

    @property
    def epsilon(self) -> float:
        cfg = self.config
        return linear_epsilon(
            self.env_steps, cfg.epsilon_start, cfg.epsilon_end, cfg.epsilon_decay_steps
        )

    def select_action(self, obs: np.ndarray, *, evaluate: bool = False) -> int:
        if not evaluate and self._rng.random() < self.epsilon:
            return int(self._rng.integers(0, self.config.action_dim))
        obs_t = torch.as_tensor(obs, dtype=torch.float32, device=self.device).unsqueeze(0)
        with torch.no_grad():
            q_values = self.q_net(obs_t)
        return int(torch.argmax(q_values, dim=1).item())

    def store_transition(
        self,
        obs: np.ndarray,
        action: int,
        reward: float,
        next_obs: np.ndarray,
        terminated: bool,
    ) -> None:
        self.replay_buffer.add(obs, action, reward, next_obs, terminated)
        self.env_steps += 1

    def sync_target_network(self) -> None:
        self.target_net.load_state_dict(self.q_net.state_dict())

    def update(self) -> float | None:
        cfg = self.config
        if len(self.replay_buffer) < cfg.min_replay_size:
            return None

        batch = self.replay_buffer.sample(cfg.batch_size, self._rng)
        obs_t = torch.as_tensor(batch.observations, dtype=torch.float32, device=self.device)
        actions_t = torch.as_tensor(batch.actions, dtype=torch.int64, device=self.device)
        rewards_t = torch.as_tensor(batch.rewards, dtype=torch.float32, device=self.device)
        next_obs_t = torch.as_tensor(
            batch.next_observations, dtype=torch.float32, device=self.device
        )
        terminateds_t = torch.as_tensor(batch.terminateds, dtype=torch.float32, device=self.device)

        q_pred = self.q_net(obs_t).gather(1, actions_t.unsqueeze(1)).squeeze(1)
        with torch.no_grad():
            next_q = self.target_net(next_obs_t)
            next_q_online = self.q_net(next_obs_t) if cfg.use_double_dqn else None
            targets = compute_bellman_targets(
                rewards_t, next_q, terminateds_t, cfg.gamma, next_q_online=next_q_online
            )

        loss = F.smooth_l1_loss(q_pred, targets)
        self.optimizer.zero_grad()
        loss.backward()
        if cfg.max_grad_norm is not None:
            nn.utils.clip_grad_norm_(self.q_net.parameters(), cfg.max_grad_norm)
        self.optimizer.step()

        self.grad_steps += 1
        if self.grad_steps % cfg.target_update_interval == 0:
            self.sync_target_network()

        return float(loss.item())

    def save_checkpoint(self, path: str | Path) -> Path:
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        payload: dict[str, Any] = {
            "config": asdict(self.config),
            "q_net_state_dict": self.q_net.state_dict(),
            "target_net_state_dict": self.target_net.state_dict(),
            "optimizer_state_dict": self.optimizer.state_dict(),
            "env_steps": self.env_steps,
            "grad_steps": self.grad_steps,
            "rng_state": self._rng.bit_generator.state,
        }
        torch.save(payload, target)
        return target

    @classmethod
    def load_checkpoint(cls, path: str | Path, device: str | None = None) -> DQNAgent:
        payload = torch.load(Path(path), map_location=device or "cpu", weights_only=False)
        raw_cfg = dict(payload["config"])
        raw_cfg["hidden_dims"] = tuple(raw_cfg["hidden_dims"])
        if device is not None:
            raw_cfg["device"] = device
        agent = cls(DQNConfig(**raw_cfg))
        agent.q_net.load_state_dict(payload["q_net_state_dict"])
        agent.target_net.load_state_dict(payload["target_net_state_dict"])
        agent.optimizer.load_state_dict(payload["optimizer_state_dict"])
        agent.env_steps = int(payload["env_steps"])
        agent.grad_steps = int(payload["grad_steps"])
        agent._rng.bit_generator.state = payload["rng_state"]
        return agent


def train_dqn(
    env: Any,
    agent: DQNAgent,
    num_episodes: int,
    *,
    seed: int = 0,
) -> list[EpisodeMetrics]:
    """Run ``num_episodes`` of DQN interaction and gradient updates."""
    if num_episodes < 1:
        raise ValueError(f"num_episodes must be >= 1, got {num_episodes!r}")

    history: list[EpisodeMetrics] = []
    for ep in range(num_episodes):
        obs, _ = env.reset(seed=seed + ep)
        total_reward = 0.0
        steps = 0
        losses: list[float] = []
        terminated = False
        truncated = False

        while not (terminated or truncated):
            action = agent.select_action(obs, evaluate=False)
            next_obs, reward, terminated, truncated, _ = env.step(action)
            agent.store_transition(obs, action, reward, next_obs, terminated)
            loss = agent.update()
            if loss is not None:
                losses.append(loss)
            obs = next_obs
            total_reward += reward
            steps += 1

        history.append(
            EpisodeMetrics(
                episode=ep,
                steps=steps,
                total_reward=float(total_reward),
                terminated=terminated,
                truncated=truncated,
                mean_loss=float(np.mean(losses)) if losses else None,
                epsilon=agent.epsilon,
            )
        )
    return history
