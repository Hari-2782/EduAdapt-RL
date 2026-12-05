import numpy as np
import pytest

from app.agent.replay_buffer import ReplayBuffer


def test_add_wraparound_and_sample_shapes():
    buf = ReplayBuffer(capacity=4, obs_dim=6)
    for i in range(6):
        obs = np.full(6, float(i), dtype=np.float32)
        next_obs = np.full(6, float(i + 1), dtype=np.float32)
        buf.add(obs, i % 5, float(i), next_obs, terminated=(i == 5))

    assert len(buf) == 4
    batch = buf.sample(3, np.random.default_rng(0))
    assert batch.observations.shape == (3, 6)
    assert batch.observations.dtype == np.float32
    assert batch.actions.shape == (3,)
    assert batch.actions.dtype == np.int64
    assert batch.rewards.shape == (3,)
    assert batch.next_observations.shape == (3, 6)
    assert batch.terminateds.shape == (3,)
    # Oldest two (0, 1) were overwritten, so all rewards must be >= 2.0
    assert (batch.rewards >= 2.0).all()


def test_sample_reproducible_with_same_rng():
    buf = ReplayBuffer(capacity=10, obs_dim=6)
    for i in range(8):
        obs = np.full(6, float(i), dtype=np.float32)
        buf.add(obs, i % 5, float(i), obs, False)

    b1 = buf.sample(4, np.random.default_rng(42))
    b2 = buf.sample(4, np.random.default_rng(42))
    np.testing.assert_array_equal(b1.actions, b2.actions)
    np.testing.assert_array_equal(b1.observations, b2.observations)


def test_invalid_buffer_operations_raise():
    with pytest.raises(ValueError):
        ReplayBuffer(capacity=0, obs_dim=6)
    with pytest.raises(ValueError):
        ReplayBuffer(capacity=10, obs_dim=0)

    buf = ReplayBuffer(capacity=5, obs_dim=6)
    with pytest.raises(ValueError):
        buf.sample(1, np.random.default_rng(0))
    with pytest.raises(ValueError):
        buf.add(np.zeros(4, dtype=np.float32), 0, 1.0, np.zeros(4, dtype=np.float32), False)
    with pytest.raises(ValueError):
        buf.add(
            np.zeros(6, dtype=np.float32), 0, float("nan"), np.zeros(6, dtype=np.float32), False
        )
