import numpy as np
import pytest

from app.evaluation import BKTAdaptivePolicy
from app.knowledge import TOPICS, BKTParams, TopicKnowledgeModel, update_bkt_mastery


def test_bkt_posterior_direction_and_bounds():
    params = BKTParams()
    p0 = params.p_init
    p_up = update_bkt_mastery(p0, True, params)
    p_down = update_bkt_mastery(p0, False, params)
    assert 0.0 <= p_down < p_up <= 1.0


def test_bkt_params_validation():
    with pytest.raises(ValueError):
        BKTParams(p_init=1.2)
    with pytest.raises(ValueError):
        BKTParams(p_slip=0.6, p_guess=0.5)


def test_topic_knowledge_model_tracks_independently():
    km = TopicKnowledgeModel()
    assert set(km.snapshot()) == set(TOPICS)
    km.update("arithmetic", True)
    km.update("arithmetic", True)
    km.update("fractions", False)
    assert km.get("arithmetic") > km.get("fractions")
    assert km.lowest_topic() == "fractions"

    with pytest.raises(ValueError):
        km.get("calculus")


def test_bkt_adaptive_policy():
    policy = BKTAdaptivePolicy()
    reset_obs = np.array([0.5, 0.5, 0.0, 0.5, 0.0, 0.0], dtype=np.float32)
    a0 = policy.select_action(reset_obs)
    assert 0 <= a0 <= 4
    # Simulate several correct steps -> difficulty should not drop
    correct_obs = np.array([0.7, 0.9, 0.2, 0.3, 0.0, 0.0], dtype=np.float32)
    a1 = policy.select_action(correct_obs)
    assert a1 >= a0
