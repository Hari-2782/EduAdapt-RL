import math

import numpy as np
import pytest

from app.agent.dqn import DQNAgent, DQNConfig
from app.evaluation import (
    HELD_OUT_PROFILES,
    FixedDifficultyPolicy,
    RandomPolicy,
    RuleBasedAdaptivePolicy,
    compare_policies,
    compute_action_entropy,
    evaluate_policy_across_seeds,
    format_comparison_table,
)
from app.rl.environment import EnvConfig


def test_random_and_fixed_policies():
    r1 = RandomPolicy(seed=3)
    r2 = RandomPolicy(seed=3)
    obs = np.zeros(6, dtype=np.float32)
    assert [r1.select_action(obs) for _ in range(10)] == [r2.select_action(obs) for _ in range(10)]

    fixed = FixedDifficultyPolicy(2)
    assert all(fixed.select_action(obs) == 2 for _ in range(5))

    with pytest.raises(ValueError):
        FixedDifficultyPolicy(5)
    with pytest.raises(ValueError):
        FixedDifficultyPolicy(True)


def test_rule_based_adaptive_policy_behavior():
    policy = RuleBasedAdaptivePolicy()
    # Mid mastery (0.5), normal accuracy (0.6), no failures -> targets ~0.58 -> Medium (2)
    normal_obs = np.array([0.5, 0.6, 0.2, 0.5, 0.0, 0.0], dtype=np.float32)
    assert policy.select_action(normal_obs) == 2

    # Repeated failures -> steps down from Medium (2) to Easy (1)
    fail_obs = np.array([0.5, 0.2, 0.2, 0.5, 0.6, 1.0], dtype=np.float32)
    assert policy.select_action(fail_obs) == 1

    # High recent accuracy & 0 failures -> steps up from Medium (2) to Hard (3)
    strong_obs = np.array([0.5, 0.9, 0.2, 0.5, 0.0, 0.0], dtype=np.float32)
    assert policy.select_action(strong_obs) == 3


def test_action_entropy():
    assert compute_action_entropy(np.array([10, 0, 0, 0, 0])) == pytest.approx(0.0)
    uniform = compute_action_entropy(np.array([10, 10, 10, 10, 10]))
    assert uniform == pytest.approx(math.log(5))


def test_multi_seed_evaluation_and_held_out_profiles():
    env_cfg = EnvConfig(max_steps=10)
    report = evaluate_policy_across_seeds(
        "fixed_medium",
        lambda _s: FixedDifficultyPolicy(2),
        env_cfg,
        seeds=[0, 1],
        episodes_per_seed=4,
        held_out_profiles=HELD_OUT_PROFILES,
    )
    assert report.num_seeds == 2
    assert report.action_entropy.mean == pytest.approx(0.0)
    assert report.unique_actions.mean == pytest.approx(1.0)
    assert 0.0 <= report.disengagement_rate.mean <= 1.0
    assert 0.0 <= report.success_rate.mean <= 1.0


def test_compare_policies_with_dqn_and_table():
    env_cfg = EnvConfig(max_steps=8)
    agent = DQNAgent(DQNConfig(seed=0))
    reports = compare_policies(
        {
            "random": lambda s: RandomPolicy(seed=s),
            "rule_based": lambda _s: RuleBasedAdaptivePolicy(),
            "dqn": lambda _s: agent,
        },
        env_cfg,
        seeds=[0, 1],
        episodes_per_seed=3,
    )
    table = format_comparison_table(reports)
    assert "random" in table and "rule_based" in table and "dqn" in table
