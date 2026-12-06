import random
import sqlite3

import pytest
from fastapi.testclient import TestClient

from app.agent.dqn import DQNAgent, DQNConfig
from app.api import ModelService, create_app
from app.tutor import ClientSession, SessionStore, generate_exercise


@pytest.mark.parametrize("difficulty", [0, 1, 2, 3, 4])
def test_generate_exercise_all_levels(difficulty):
    rng = random.Random(42)
    for _ in range(15):
        ex = generate_exercise(difficulty, rng=rng)
        assert ex.difficulty == difficulty
        assert isinstance(ex.answer, int)
        assert ex.prompt


def test_generate_exercise_invalid_difficulty():
    with pytest.raises(ValueError):
        generate_exercise(5)


def test_client_session_retries_and_elo_update():
    sess = ClientSession(session_id="s1")
    ex = sess.start_exercise(2)
    wrong = sess.submit_answer(ex.answer + 999, response_time_seconds=4.0)
    assert wrong["finished_exercise"] is False
    assert wrong["attempts_left"] == 2

    right = sess.submit_answer(ex.answer, response_time_seconds=8.0)
    assert right["finished_exercise"] is True
    assert right["correct"] is True
    assert right["attempts_used"] == 2
    assert sess.est_mastery > 0.5
    assert sess.step_count == 1


def test_tutor_api_and_sqlite_persistence(tmp_path):
    db_path = tmp_path / "sessions.db"
    store = SessionStore(db_path=db_path)
    assert store.db_path.is_file()

    agent = DQNAgent(DQNConfig(seed=0))
    app = create_app(
        ModelService(model=agent.q_net, model_source="in-memory"),
        session_db_path=db_path,
    )

    with TestClient(app) as client:
        start = client.post("/tutor/start")
        assert start.status_code == 200
        sdata = start.json()
        sid = sdata["session_id"]
        assert "answer" not in sdata["exercise"]

        # Give up so it finishes in 1 step regardless of generated numbers
        ans = client.post(
            "/tutor/answer",
            json={"session_id": sid, "give_up": True, "response_time_seconds": 12.0},
        )
        assert ans.status_code == 200
        adata = ans.json()
        assert adata["finished_exercise"] is True
        assert adata["correct"] is False
        assert "next_exercise" in adata
        assert adata["estimated_mastery"] < 0.5

    with sqlite3.connect(db_path) as conn:
        rows = conn.execute("SELECT session_id, step, correct FROM interactions").fetchall()
    assert len(rows) == 1
    assert rows[0][0] == sid
