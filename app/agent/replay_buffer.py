"""Fixed-capacity experience replay buffer using pre-allocated NumPy arrays.

Stores ``terminated`` (genuine terminal disengagement) rather than ``terminated or truncated``
so that Bellman targets can still bootstrap on time-limit truncations.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class ReplayBatch:
    """Mini-batch of transitions sampled from ``ReplayBuffer``."""

    observations: np.ndarray
    actions: np.ndarray
    rewards: np.ndarray
    next_observations: np.ndarray
    terminateds: np.ndarray


class ReplayBuffer:
    """Ring-buffer experience replay for off-policy DQN training."""

    def __init__(self, capacity: int, obs_dim: int) -> None:
        if isinstance(capacity, bool) or not isinstance(capacity, int) or capacity < 1:
            raise ValueError(f"capacity must be an integer >= 1, got {capacity!r}")
        if isinstance(obs_dim, bool) or not isinstance(obs_dim, int) or obs_dim < 1:
            raise ValueError(f"obs_dim must be an integer >= 1, got {obs_dim!r}")

        self._capacity = capacity
        self._obs_dim = obs_dim
        self._ptr = 0
        self._size = 0

        self._observations = np.zeros((capacity, obs_dim), dtype=np.float32)
        self._actions = np.zeros(capacity, dtype=np.int64)
        self._rewards = np.zeros(capacity, dtype=np.float32)
        self._next_observations = np.zeros((capacity, obs_dim), dtype=np.float32)
        self._terminateds = np.zeros(capacity, dtype=np.float32)

    @property
    def capacity(self) -> int:
        return self._capacity

    def __len__(self) -> int:
        return self._size

    def add(
        self,
        obs: np.ndarray,
        action: int,
        reward: float,
        next_obs: np.ndarray,
        terminated: bool,
    ) -> None:
        obs_arr = np.asarray(obs, dtype=np.float32)
        next_obs_arr = np.asarray(next_obs, dtype=np.float32)
        if obs_arr.shape != (self._obs_dim,) or next_obs_arr.shape != (self._obs_dim,):
            raise ValueError(
                f"Expected obs shape ({self._obs_dim},), "
                f"got {obs_arr.shape} and {next_obs_arr.shape}"
            )
        if not (np.isfinite(obs_arr).all() and np.isfinite(next_obs_arr).all()):
            raise ValueError("Observations stored in ReplayBuffer must be finite")
        if not np.isfinite(reward):
            raise ValueError(f"Reward must be finite, got {reward!r}")

        idx = self._ptr
        self._observations[idx] = obs_arr
        self._actions[idx] = int(action)
        self._rewards[idx] = float(reward)
        self._next_observations[idx] = next_obs_arr
        self._terminateds[idx] = 1.0 if terminated else 0.0

        self._ptr = (self._ptr + 1) % self._capacity
        self._size = min(self._size + 1, self._capacity)

    def sample(self, batch_size: int, rng: np.random.Generator) -> ReplayBatch:
        if isinstance(batch_size, bool) or not isinstance(batch_size, int) or batch_size < 1:
            raise ValueError(f"batch_size must be an integer >= 1, got {batch_size!r}")
        if batch_size > self._size:
            raise ValueError(
                f"Cannot sample batch_size={batch_size} from buffer of size {self._size}"
            )

        indices = rng.integers(0, self._size, size=batch_size)
        return ReplayBatch(
            observations=self._observations[indices],
            actions=self._actions[indices],
            rewards=self._rewards[indices],
            next_observations=self._next_observations[indices],
            terminateds=self._terminateds[indices],
        )
