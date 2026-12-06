import numpy as np
from fastapi.testclient import TestClient

from app.agent.dqn import DQNAgent, DQNConfig
from app.api import DIFFICULTY_LABELS, ModelService, create_app

VALID_PAYLOAD = {
    "estimated_mastery": 0.5,
    "recent_accuracy": 0.75,
    "normalized_response_time": 0.2,
    "previous_difficulty": 0.5,
    "consecutive_incorrect": 0.0,
    "previous_attempts": 0.0,
}


def test_health_and_503_when_model_not_loaded():
    app = create_app(ModelService(model=None, model_source=None))
    with TestClient(app) as client:
        root = client.get("/")
        assert root.status_code == 200
        assert "EduAdapt RL" in root.text

        health = client.get("/health")
        assert health.status_code == 200
        assert health.json()["model_loaded"] is False

        info = client.get("/model-info")
        assert info.status_code == 200
        assert len(info.json()["observation_features"]) == 6

        rec = client.post("/recommend", json=VALID_PAYLOAD)
        assert rec.status_code == 503


def test_recommend_from_checkpoint(tmp_path):
    agent = DQNAgent(DQNConfig(seed=4))
    ckpt = agent.save_checkpoint(tmp_path / "model.pt")
    service = ModelService.from_checkpoint(ckpt)
    app = create_app(service)

    with TestClient(app) as client:
        root = client.get("/")
        assert root.status_code == 200
        assert "EduAdapt RL" in root.text

        health = client.get("/health")
        assert health.status_code == 200
        assert health.json()["model_loaded"] is True

        resp = client.post("/recommend", json=VALID_PAYLOAD)
        assert resp.status_code == 200
        data = resp.json()
        assert 0 <= data["action"] <= 4
        assert data["difficulty_label"] == DIFFICULTY_LABELS[data["action"]]
        assert len(data["q_values"]) == 5
        assert data["action"] == int(np.argmax(data["q_values"]))
        assert "synthetic" in data["synthetic_disclaimer"].lower()


def test_recommend_validation_errors():
    agent = DQNAgent(DQNConfig(seed=0))
    app = create_app(ModelService(model=agent.q_net, model_source="in-memory"))

    with TestClient(app) as client:
        bad_range = {**VALID_PAYLOAD, "estimated_mastery": 1.5}
        assert client.post("/recommend", json=bad_range).status_code == 422

        bad_neg = {**VALID_PAYLOAD, "recent_accuracy": -0.1}
        assert client.post("/recommend", json=bad_neg).status_code == 422

        missing = {"estimated_mastery": 0.5}
        assert client.post("/recommend", json=missing).status_code == 422


def test_simulate_session_endpoints():
    agent = DQNAgent(DQNConfig(seed=0))
    app = create_app(ModelService(model=agent.q_net, model_source="in-memory"))

    with TestClient(app) as client:
        start = client.post("/simulate/start?profile=beginner&seed=0")
        assert start.status_code == 200
        assert start.json()["profile"] == "beginner"

        step = client.post("/simulate/step")
        assert step.status_code == 200
        data = step.json()
        assert data["step"] == 1
        assert 0 <= data["action"] <= 4
