import math

import pytest

from app.rl.reward import RewardConfig, compute_reward

CFG = RewardConfig()


def test_components_finite_and_total_is_sum():
    r = compute_reward(0.03, 0.6, True, 0, False, CFG)
    d = r.as_dict()
    assert all(math.isfinite(v) for v in d.values())
    parts = r.learning_gain + r.challenge + r.success + r.repeated_failure + r.disengagement
    assert r.total == pytest.approx(parts)


def test_zero_weights_give_zero():
    cfg = RewardConfig(
        w_learning_gain=0, w_challenge=0, w_success=0, w_repeated_failure=0, w_disengagement=0
    )
    assert compute_reward(0.05, 0.5, True, 5, True, cfg).total == 0.0


def test_challenge_band():
    assert compute_reward(0, 0.5, False, 0, False, CFG).challenge == CFG.w_challenge
    assert compute_reward(0, 0.95, False, 0, False, CFG).challenge == 0.0
    assert compute_reward(0, 0.1, False, 0, False, CFG).challenge == 0.0


def test_repeated_failure_threshold():
    t = CFG.repeated_failure_threshold
    assert compute_reward(0, 0.5, False, t - 1, False, CFG).repeated_failure == 0.0
    assert compute_reward(0, 0.5, False, t, False, CFG).repeated_failure == -CFG.w_repeated_failure


def test_disengagement_penalty():
    assert compute_reward(0, 0.5, False, 0, True, CFG).disengagement == -CFG.w_disengagement


def test_easy_exercise_scores_lower_than_productive_one():
    easy = compute_reward(0.001, 0.99, True, 0, False, CFG)
    zpd = compute_reward(0.04, 0.6, True, 0, False, CFG)
    assert easy.total < zpd.total


def test_invalid_config_raises():
    with pytest.raises(ValueError):
        RewardConfig(w_success=-1)
    with pytest.raises(ValueError):
        RewardConfig(challenge_band=(0.8, 0.3))
    with pytest.raises(ValueError):
        RewardConfig(reference_gain=0)
    with pytest.raises(ValueError):
        RewardConfig(repeated_failure_threshold=0)
