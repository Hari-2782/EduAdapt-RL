import dataclasses
import math

import numpy as np
import pytest
from gymnasium.utils.env_checker import check_env

from app.rl import EduAdaptEnv, EnvConfig
from app.simulation.student_simulator import SimulatorConfig


def no_quit_config(max_steps=10):
    sim = SimulatorConfig(base_disengagement_hazard=0.0, frustration_hazard=0.0, boredom_hazard=0.0)
    return EnvConfig(max_steps=max_steps, simulator=sim)


def test_check_env_passes():
    check_env(EduAdaptEnv(), skip_render_check=True)


def test_reset_contract():
    env = EduAdaptEnv()
    obs, info = env.reset(seed=0)
    assert isinstance(obs, np.ndarray) and obs.dtype == np.float32 and obs.shape == (6,)
    assert isinstance(info, dict) and info["synthetic"] is True
    assert env.observation_space.contains(obs)


def test_step_contract():
    env = EduAdaptEnv()
    env.reset(seed=0)
    obs, reward, terminated, truncated, info = env.step(2)
    assert isinstance(obs, np.ndarray) and obs.dtype == np.float32
    assert isinstance(reward, float)
    assert isinstance(terminated, bool) and isinstance(truncated, bool)
    assert isinstance(info, dict)
    assert "reward_components" in info and "eval" in info


@pytest.mark.parametrize("profile", ["beginner", "intermediate", "advanced"])
def test_observations_valid_and_rewards_finite(profile):
    env = EduAdaptEnv()
    for seed in range(10):
        obs, _ = env.reset(seed=seed, options={"profile": profile})
        env.action_space.seed(seed)
        done = False
        while not done:
            obs, reward, terminated, truncated, info = env.step(int(env.action_space.sample()))
            assert env.observation_space.contains(obs)
            assert np.isfinite(obs).all()
            assert math.isfinite(reward)
            assert all(math.isfinite(v) for v in info["reward_components"].values())
            done = terminated or truncated


def test_truncation_exactly_at_max_steps():
    env = EduAdaptEnv(no_quit_config(max_steps=7))
    env.reset(seed=1)
    for i in range(1, 8):
        _, _, terminated, truncated, info = env.step(2)
        assert terminated is False
        assert truncated is (i == 7)
        assert info["step"] == i


def test_forced_termination():
    sim = SimulatorConfig(base_disengagement_hazard=1.0)
    env = EduAdaptEnv(EnvConfig(simulator=sim))
    env.reset(seed=0)
    _, _, terminated, truncated, _ = env.step(2)
    assert terminated is True and truncated is False


@pytest.mark.parametrize("bad", [-1, 5, 2.5, True, "1"])
def test_invalid_actions_raise(bad):
    env = EduAdaptEnv()
    env.reset(seed=0)
    with pytest.raises(ValueError):
        env.step(bad)


def test_numpy_integer_action_accepted():
    env = EduAdaptEnv()
    env.reset(seed=0)
    env.step(np.int64(2))


def test_step_before_reset_and_after_done_raise():
    env = EduAdaptEnv(no_quit_config(max_steps=1))
    with pytest.raises(RuntimeError):
        env.step(0)
    env.reset(seed=0)
    env.step(0)
    with pytest.raises(RuntimeError):
        env.step(0)


def test_same_seed_same_trace():
    def trace(seed):
        env = EduAdaptEnv()
        obs, _ = env.reset(seed=seed)
        out = [obs.copy()]
        for a in [2, 3, 1, 4, 0, 2, 2, 3, 1, 2]:
            obs, r, te, tr, _ = env.step(a)
            out.append((obs.copy(), r, te, tr))
            if te or tr:
                break
        return out

    t1, t2 = trace(5), trace(5)
    assert len(t1) == len(t2)
    np.testing.assert_array_equal(t1[0], t2[0])
    for x, y in zip(t1[1:], t2[1:], strict=True):
        np.testing.assert_array_equal(x[0], y[0])
        assert x[1:] == y[1:]


def test_profile_option_and_unknown_profile():
    env = EduAdaptEnv()
    _, info = env.reset(seed=0, options={"profile": "advanced"})
    assert info["profile"] == "advanced"
    with pytest.raises(ValueError):
        env.reset(seed=0, options={"profile": "nope"})


def test_config_validation():
    with pytest.raises(ValueError):
        EnvConfig(max_steps=0)
    with pytest.raises(ValueError):
        EnvConfig(profiles=("wizard",))
    with pytest.raises(ValueError):
        dataclasses.replace(EnvConfig(), elo_learning_rate=0.0)
