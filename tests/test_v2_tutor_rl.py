import math

import pytest
import torch
from fastapi.testclient import TestClient
from gymnasium.utils.env_checker import check_env

from app.agent.dqn import DQNAgent, DQNConfig, compute_bellman_targets, train_dqn
from app.api import ModelService, create_app
from app.knowledge import SpacedRepetitionTracker, TopicKnowledgeModel, unmet_prerequisite
from app.rl.tutor_env import TutorEnv, TutorEnvConfig
from app.tutor.exercises import diagnose_misconception, generate_exercise


def test_prerequisites_and_spaced_repetition():
    km = TopicKnowledgeModel()
    assert unmet_prerequisite("fractions", km, threshold=0.5) == "arithmetic"
    km.update("arithmetic", True)
    km.update("arithmetic", True)
    assert km.get("arithmetic") > 0.5
    assert unmet_prerequisite("fractions", km, threshold=0.5) is None

    sr = SpacedRepetitionTracker(base_stability=2.0, retention_threshold=0.7)
    sr.record_practice("fractions", step=1, correct=False)
    assert sr.retention("fractions", current_step=1) == pytest.approx(1.0)
    assert "fractions" in sr.due_topics(current_step=10)


def test_diagnose_misconception():
    ex = generate_exercise(2, topic="algebra")
    sign_msg = diagnose_misconception(ex, -ex.answer)
    assert "Sign error" in sign_msg

    frac_ex = generate_exercise(1, topic="fractions")
    assert "denominator" in diagnose_misconception(frac_ex, frac_ex.answer + 10)


def test_double_dqn_bellman_target_and_update():
    rewards = torch.tensor([1.0], dtype=torch.float32)
    # Target net prefers action 0 (value 10.0), online net prefers action 1 (target value 3.0)
    next_q_target = torch.tensor([[10.0, 3.0]], dtype=torch.float32)
    next_q_online = torch.tensor([[1.0, 9.0]], dtype=torch.float32)
    terminateds = torch.tensor([0.0], dtype=torch.float32)

    double_target = compute_bellman_targets(
        rewards, next_q_target, terminateds, gamma=0.9, next_q_online=next_q_online
    )
    assert double_target[0].item() == pytest.approx(1.0 + 0.9 * 3.0)


def test_tutor_env_check_and_double_dqn_smoke():
    env = TutorEnv(TutorEnvConfig(max_steps=8))
    check_env(env, skip_render_check=True)

    cfg = DQNConfig(
        obs_dim=8,
        action_dim=6,
        batch_size=4,
        buffer_capacity=64,
        min_replay_size=8,
        target_update_interval=5,
        epsilon_decay_steps=30,
        use_double_dqn=True,
        seed=0,
    )
    agent = DQNAgent(cfg)
    history = train_dqn(env, agent, num_episodes=5, seed=0)
    assert len(history) == 5
    assert all(math.isfinite(m.total_reward) for m in history)


def test_assessment_api_pre_and_post_flow(tmp_path):
    db_path = tmp_path / "assess.db"
    agent = DQNAgent(DQNConfig(seed=0))
    app = create_app(
        ModelService(model=agent.q_net, model_source="in-memory"),
        session_db_path=db_path,
    )

    with TestClient(app) as client:
        pre = client.post("/assessment/start?session_id=s1&phase=pre_test").json()
        assert len(pre["questions"]) == 4
        pre_sub = client.post(
            "/assessment/submit",
            json={"assessment_id": pre["assessment_id"], "answers": {"arithmetic": None}},
        )
        assert pre_sub.status_code == 200
        assert pre_sub.json()["phase"] == "pre_test"

        post = client.post("/assessment/start?session_id=s1&phase=post_test").json()
        post_sub = client.post(
            "/assessment/submit",
            json={"assessment_id": post["assessment_id"], "answers": {"arithmetic": None}},
        )
        assert post_sub.status_code == 200
        assert post_sub.json()["pre_to_post_gain"] is not None
