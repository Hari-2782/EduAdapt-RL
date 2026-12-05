import math

import numpy as np
import pytest
import torch

from app.agent import DQNAgent, DQNConfig, compute_bellman_targets, linear_epsilon, train_dqn
from app.rl import EduAdaptEnv, EnvConfig


def test_config_validation():
    with pytest.raises(ValueError):
        DQNConfig(gamma=1.5)
    with pytest.raises(ValueError):
        DQNConfig(learning_rate=0.0)
    with pytest.raises(ValueError):
        DQNConfig(buffer_capacity=16, batch_size=32)
    with pytest.raises(ValueError):
        DQNConfig(min_replay_size=16, batch_size=32)
    with pytest.raises(ValueError):
        DQNConfig(epsilon_start=0.2, epsilon_end=0.5)


def test_linear_epsilon_schedule():
    assert linear_epsilon(0, 1.0, 0.05, 100) == pytest.approx(1.0)
    assert linear_epsilon(50, 1.0, 0.05, 100) == pytest.approx(0.525)
    assert linear_epsilon(200, 1.0, 0.05, 100) == pytest.approx(0.05)


def test_bellman_targets_bootstrap_only_when_not_terminated():
    rewards = torch.tensor([1.0, 2.0], dtype=torch.float32)
    next_q = torch.tensor([[1.0, 4.0, 2.0], [3.0, 5.0, 1.0]], dtype=torch.float32)
    terminateds = torch.tensor([0.0, 1.0], dtype=torch.float32)

    targets = compute_bellman_targets(rewards, next_q, terminateds, gamma=0.9)
    # Row 0 (non-terminated / truncated): 1.0 + 0.9 * 4.0 = 4.6
    # Row 1 (terminated): 2.0 + 0.0 = 2.0
    assert targets[0].item() == pytest.approx(4.6)
    assert targets[1].item() == pytest.approx(2.0)


def test_update_waits_for_min_replay_and_syncs_target():
    cfg = DQNConfig(
        batch_size=4,
        buffer_capacity=32,
        min_replay_size=4,
        target_update_interval=2,
        seed=7,
    )
    agent = DQNAgent(cfg)
    obs = np.full(6, 0.5, dtype=np.float32)

    for _ in range(3):
        agent.store_transition(obs, 1, 0.5, obs, False)
        assert agent.update() is None

    agent.store_transition(obs, 1, 0.5, obs, False)
    loss1 = agent.update()
    assert loss1 is not None and math.isfinite(loss1)
    assert agent.grad_steps == 1

    # After 1 update (< interval 2), target_net should differ from updated q_net.
    diffs = [
        not torch.equal(p_q, p_t)
        for p_q, p_t in zip(agent.q_net.parameters(), agent.target_net.parameters(), strict=True)
    ]
    assert any(diffs)

    # On the 2nd update, target_net syncs with q_net.
    loss2 = agent.update()
    assert loss2 is not None and math.isfinite(loss2)
    assert agent.grad_steps == 2
    for p_q, p_t in zip(agent.q_net.parameters(), agent.target_net.parameters(), strict=True):
        assert torch.equal(p_q, p_t)


def test_checkpoint_save_and_load_roundtrip(tmp_path):
    cfg = DQNConfig(batch_size=4, buffer_capacity=32, min_replay_size=4, seed=3)
    agent = DQNAgent(cfg)
    obs = np.linspace(0.1, 0.6, 6, dtype=np.float32)
    for i in range(6):
        agent.store_transition(obs, i % 5, 0.2, obs, False)
        agent.update()

    ckpt_path = tmp_path / "dqn.pt"
    agent.save_checkpoint(ckpt_path)
    loaded = DQNAgent.load_checkpoint(ckpt_path)

    assert loaded.env_steps == agent.env_steps
    assert loaded.grad_steps == agent.grad_steps
    assert loaded.epsilon == pytest.approx(agent.epsilon)
    assert loaded.select_action(obs, evaluate=True) == agent.select_action(obs, evaluate=True)
    for p1, p2 in zip(agent.q_net.parameters(), loaded.q_net.parameters(), strict=True):
        assert torch.equal(p1, p2)


def test_train_dqn_smoke_and_reproducible():
    def run_short(seed: int):
        env = EduAdaptEnv(EnvConfig(max_steps=10))
        cfg = DQNConfig(
            batch_size=8,
            buffer_capacity=128,
            min_replay_size=16,
            target_update_interval=10,
            epsilon_decay_steps=50,
            seed=seed,
        )
        agent = DQNAgent(cfg)
        return train_dqn(env, agent, num_episodes=6, seed=seed)

    h1 = run_short(12)
    h2 = run_short(12)
    assert len(h1) == 6
    assert all(math.isfinite(m.total_reward) for m in h1)
    assert [m.total_reward for m in h1] == pytest.approx([m.total_reward for m in h2])
    assert [m.steps for m in h1] == [m.steps for m in h2]
