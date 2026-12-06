import random
import sqlite3

import pytest
from fastapi.testclient import TestClient

from app.agent.dqn import DQNAgent, DQNConfig
from app.api import ModelService, create_app
from app.knowledge import TOPICS
from app.tutor import ClientSession, SessionStore, generate_exercise


@pytest.mark.parametrize("topic", TOPICS)
@pytest.mark.parametrize("difficulty", [0, 1, 2, 3, 4])
def test_generate_exercise_all_topics_and_levels(topic, difficulty):
    rng = random.Random(42)
    for _ in range(5):
        ex = generate_exercise(difficulty, topic=topic, rng=rng)
        assert ex.topic == topic
        assert ex.difficulty == difficulty
        assert isinstance(ex.answer, int)
        assert ex.prompt and ex.hint and ex.worked_solution


def test_generate_exercise_invalid_args():
    with pytest.raises(ValueError):
        generate_exercise(5)
    with pytest.raises(ValueError):
        generate_exercise(0, topic="calculus")


def test_client_session_retries_bkt_and_elo_update():
    sess = ClientSession(session_id="s1", selected_topic="fractions")
    ex = sess.start_exercise(2)
    assert ex.topic == "fractions"
    wrong = sess.submit_answer(ex.answer + 999, response_time_seconds=4.0)
    assert wrong["finished_exercise"] is False
    assert wrong["attempts_left"] == 2

    right = sess.submit_answer(ex.answer, response_time_seconds=8.0)
    assert right["finished_exercise"] is True
    assert right["correct"] is True
    assert right["worked_solution"] == ex.worked_solution
    assert sess.est_mastery > 0.5
    assert sess.knowledge.get("fractions") > 0.30
    assert sess.step_count == 1


def test_tutor_api_hint_bkt_and_sqlite_persistence(tmp_path):
    db_path = tmp_path / "sessions.db"
    store = SessionStore(db_path=db_path)
    assert store.db_path.is_file()

    agent = DQNAgent(DQNConfig(seed=0))
    app = create_app(
        ModelService(model=agent.q_net, model_source="in-memory"),
        session_db_path=db_path,
    )

    with TestClient(app) as client:
        start = client.post("/tutor/start?topic=algebra")
        assert start.status_code == 200
        sdata = start.json()
        sid = sdata["session_id"]
        assert sdata["exercise"]["topic"] == "algebra"
        assert "answer" not in sdata["exercise"]
        assert set(sdata["topic_mastery"]) == set(TOPICS)

        hint = client.post("/tutor/hint", json={"session_id": sid})
        assert hint.status_code == 200
        assert hint.json()["hint"]

        ans = client.post(
            "/tutor/answer",
            json={"session_id": sid, "give_up": True, "response_time_seconds": 12.0},
        )
        assert ans.status_code == 200
        adata = ans.json()
        assert adata["finished_exercise"] is True
        assert adata["correct"] is False
        assert adata["worked_solution"]
        assert "next_exercise" in adata

        restored = client.get(f"/tutor/session/{sid}")
        assert restored.status_code == 200
        rdata = restored.json()
        assert rdata["session_id"] == sid
        assert len(rdata["history"]) == 1
        assert rdata["exercise"]["exercise_id"] == adata["next_exercise"]["exercise_id"]

        assert client.get("/tutor/session/doesnotexist").status_code == 404

    with sqlite3.connect(db_path) as conn:
        rows = conn.execute(
            "SELECT session_id, topic, step, correct, bkt_mastery_after FROM interactions"
        ).fetchall()
    assert len(rows) == 1
    assert rows[0][0] == sid
    assert rows[0][1] == "algebra"
