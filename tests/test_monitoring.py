import pytest
from fastapi.testclient import TestClient

from app.agent.dqn import DQNAgent, DQNConfig
from app.api import InferenceMonitor, ModelService, create_app

VALID_PAYLOAD = {
    "estimated_mastery": 0.4,
    "recent_accuracy": 0.8,
    "normalized_response_time": 0.25,
    "previous_difficulty": 0.5,
    "consecutive_incorrect": 0.0,
    "previous_attempts": 0.0,
}


def test_inference_monitor_unit():
    mon = InferenceMonitor()
    mon.record_success("medium", 2.5, [0.4, 0.8, 0.25, 0.5, 0.0, 0.0])
    mon.record_error("model_not_loaded", 0.5)

    snap = mon.snapshot()
    assert snap.total_requests == 2
    assert snap.error_requests == 1
    assert snap.action_counts["medium"] == 1
    assert snap.feature_means["estimated_mastery"] == pytest.approx(0.4)
    assert snap.max_latency_ms == pytest.approx(2.5)

    prom = mon.to_prometheus_text()
    assert "eduadapt_requests_total 2" in prom
    assert "eduadapt_errors_total 1" in prom
    assert 'eduadapt_action_count{difficulty="medium"} 1' in prom


def test_api_metrics_endpoints():
    agent = DQNAgent(DQNConfig(seed=0))
    app = create_app(ModelService(model=agent.q_net, model_source="in-memory"))

    with TestClient(app) as client:
        assert client.post("/recommend", json=VALID_PAYLOAD).status_code == 200
        assert client.post("/recommend", json=VALID_PAYLOAD).status_code == 200

        m = client.get("/metrics")
        assert m.status_code == 200
        data = m.json()
        assert data["total_requests"] == 2
        assert data["error_requests"] == 0
        assert data["feature_means"]["estimated_mastery"] == pytest.approx(0.4)

        prom = client.get("/metrics/prometheus")
        assert prom.status_code == 200
        assert "eduadapt_requests_total 2" in prom.text
