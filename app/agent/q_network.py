"""Multi-layer perceptron Q-network for discrete action-value estimation."""

from __future__ import annotations

import torch
from torch import nn


class QNetwork(nn.Module):
    """Maps a flat observation vector to Q(s, a) values for each discrete action."""

    def __init__(
        self,
        obs_dim: int,
        action_dim: int,
        hidden_dims: tuple[int, ...] = (64, 64),
    ) -> None:
        super().__init__()
        if isinstance(obs_dim, bool) or not isinstance(obs_dim, int) or obs_dim < 1:
            raise ValueError(f"obs_dim must be an integer >= 1, got {obs_dim!r}")
        if isinstance(action_dim, bool) or not isinstance(action_dim, int) or action_dim < 1:
            raise ValueError(f"action_dim must be an integer >= 1, got {action_dim!r}")
        if not hidden_dims or any(
            isinstance(h, bool) or not isinstance(h, int) or h < 1 for h in hidden_dims
        ):
            raise ValueError(
                f"hidden_dims must be non-empty positive integers, got {hidden_dims!r}"
            )

        self.obs_dim = obs_dim
        self.action_dim = action_dim
        self.hidden_dims = tuple(hidden_dims)

        layers: list[nn.Module] = []
        in_dim = obs_dim
        for h in self.hidden_dims:
            layers.append(nn.Linear(in_dim, h))
            layers.append(nn.ReLU())
            in_dim = h
        layers.append(nn.Linear(in_dim, action_dim))
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)
