"""Real client session state, BKT topic mastery, and SQLite persistence."""

from __future__ import annotations

import math
import sqlite3
import uuid
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from app.knowledge.bkt import TOPICS, TopicKnowledgeModel
from app.knowledge.curriculum import SpacedRepetitionTracker, unmet_prerequisite
from app.rl.environment import EnvConfig
from app.tutor.exercises import MathExercise, diagnose_misconception, generate_exercise


def _sigmoid(x: float) -> float:
    if x >= 0:
        return 1.0 / (1.0 + math.exp(-x))
    e = math.exp(x)
    return e / (1.0 + e)


@dataclass
class ClientSession:
    """Tracks one real user's observable history and per-topic BKT mastery."""

    session_id: str
    selected_topic: str = "auto"
    config: EnvConfig = field(default_factory=EnvConfig)
    knowledge: TopicKnowledgeModel = field(default_factory=TopicKnowledgeModel)
    retention: SpacedRepetitionTracker = field(default_factory=SpacedRepetitionTracker)
    est_mastery: float = 0.5
    outcomes: deque[int] = field(default_factory=lambda: deque(maxlen=5))
    last_time_seconds: float = 0.0
    prev_difficulty: float = 0.5
    consecutive_incorrect: int = 0
    prev_attempts: int = 0
    step_count: int = 0
    current_exercise: MathExercise | None = None
    current_attempts: int = 0

    def __post_init__(self) -> None:
        if self.selected_topic != "auto" and self.selected_topic not in TOPICS:
            raise ValueError(
                f"Unknown topic {self.selected_topic!r}. Expected 'auto' or one of {TOPICS}"
            )

    def pick_topic(self) -> str:
        if self.selected_topic != "auto":
            pre = unmet_prerequisite(self.selected_topic, self.knowledge, threshold=0.25)
            return pre if pre is not None else self.selected_topic
        due = self.retention.due_topics(self.step_count)
        if due:
            return due[0]
        return self.knowledge.lowest_topic()

    def to_observation(self) -> np.ndarray:
        cfg = self.config
        acc = sum(self.outcomes) / len(self.outcomes) if self.outcomes else 0.5
        k = cfg.simulator.max_attempts
        attempts = (self.prev_attempts - 1) / (k - 1) if (k > 1 and self.prev_attempts > 0) else 0.0
        obs = np.array(
            [
                self.est_mastery,
                acc,
                min(self.last_time_seconds / cfg.max_response_time_seconds, 1.0),
                self.prev_difficulty,
                min(self.consecutive_incorrect, cfg.consecutive_incorrect_cap)
                / cfg.consecutive_incorrect_cap,
                attempts,
            ],
            dtype=np.float64,
        )
        return np.clip(obs, 0.0, 1.0).astype(np.float32)

    @property
    def recent_accuracy(self) -> float:
        return sum(self.outcomes) / len(self.outcomes) if self.outcomes else 0.5

    def start_exercise(self, difficulty: int, topic: str | None = None) -> MathExercise:
        chosen_topic = topic or self.pick_topic()
        ex = generate_exercise(difficulty, topic=chosen_topic)
        self.current_exercise = ex
        self.current_attempts = 0
        return ex

    def submit_answer(
        self,
        answer: int | None,
        response_time_seconds: float,
        *,
        give_up: bool = False,
    ) -> dict[str, object]:
        if self.current_exercise is None:
            raise RuntimeError("No active exercise in session")

        ex = self.current_exercise
        max_attempts = self.config.simulator.max_attempts
        self.current_attempts += 1
        correct = (not give_up) and (answer is not None) and (int(answer) == ex.answer)

        finished = correct or give_up or (self.current_attempts >= max_attempts)
        if not finished:
            return {
                "correct": False,
                "finished_exercise": False,
                "attempts_used": self.current_attempts,
                "attempts_left": max_attempts - self.current_attempts,
                "misconception": diagnose_misconception(ex, answer),
            }

        sim_cfg = self.config.simulator
        g = sim_cfg.guess_probability
        p_hat = g + (1.0 - g) * _sigmoid(
            sim_cfg.slope * (self.est_mastery - sim_cfg.difficulty_levels[ex.difficulty])
        )
        self.est_mastery = float(
            np.clip(
                self.est_mastery + self.config.elo_learning_rate * (float(correct) - p_hat),
                0.0,
                1.0,
            )
        )
        bkt_after = self.knowledge.update(ex.topic, correct)
        self.retention.record_practice(ex.topic, self.step_count + 1, correct)

        self.outcomes.append(int(correct))
        self.last_time_seconds = max(0.0, float(response_time_seconds))
        self.prev_difficulty = ex.difficulty / 4.0
        self.consecutive_incorrect = 0 if correct else self.consecutive_incorrect + 1
        self.prev_attempts = self.current_attempts
        self.step_count += 1
        self.current_exercise = None

        return {
            "correct": correct,
            "finished_exercise": True,
            "correct_answer": ex.answer,
            "worked_solution": ex.worked_solution,
            "misconception": "" if correct else diagnose_misconception(ex, answer),
            "attempts_used": self.current_attempts,
            "attempts_left": 0,
            "topic": ex.topic,
            "bkt_mastery_after": bkt_after,
            "difficulty": ex.difficulty,
            "difficulty_label": ex.difficulty_label,
            "prompt": ex.prompt,
        }


class SessionStore:
    """In-memory active sessions + SQLite persistence for completed exercises."""

    def __init__(self, db_path: str | Path = "data/client_sessions.db") -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._sessions: dict[str, ClientSession] = {}
        self._init_db()

    def _init_db(self) -> None:
        with sqlite3.connect(self.db_path) as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS interactions (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    session_id TEXT NOT NULL,
                    step INTEGER NOT NULL,
                    topic TEXT NOT NULL DEFAULT 'arithmetic',
                    difficulty INTEGER NOT NULL,
                    prompt TEXT NOT NULL,
                    correct INTEGER NOT NULL,
                    attempts_used INTEGER NOT NULL,
                    response_time_seconds REAL NOT NULL,
                    est_mastery_after REAL NOT NULL,
                    bkt_mastery_after REAL NOT NULL DEFAULT 0.3,
                    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
                )
                """
            )
            cols = {row[1] for row in conn.execute("PRAGMA table_info(interactions)").fetchall()}
            if "topic" not in cols:
                conn.execute(
                    "ALTER TABLE interactions ADD COLUMN topic TEXT NOT NULL DEFAULT 'arithmetic'"
                )
            if "bkt_mastery_after" not in cols:
                conn.execute(
                    "ALTER TABLE interactions ADD COLUMN "
                    "bkt_mastery_after REAL NOT NULL DEFAULT 0.3"
                )

    def create_session(self, topic: str = "auto") -> ClientSession:
        sid = uuid.uuid4().hex[:12]
        sess = ClientSession(session_id=sid, selected_topic=topic)
        self._sessions[sid] = sess
        return sess

    def get(self, session_id: str) -> ClientSession | None:
        return self._sessions.get(session_id)

    def log_interaction(
        self,
        session: ClientSession,
        topic: str,
        difficulty: int,
        prompt: str,
        correct: bool,
        attempts_used: int,
        response_time_seconds: float,
        bkt_mastery_after: float,
    ) -> None:
        with sqlite3.connect(self.db_path) as conn:
            conn.execute(
                """
                INSERT INTO interactions (
                    session_id, step, topic, difficulty, prompt, correct,
                    attempts_used, response_time_seconds, est_mastery_after, bkt_mastery_after
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    session.session_id,
                    session.step_count,
                    topic,
                    difficulty,
                    prompt,
                    int(correct),
                    attempts_used,
                    float(response_time_seconds),
                    session.est_mastery,
                    float(bkt_mastery_after),
                ),
            )

    def get_history(self, session_id: str) -> list[dict[str, object]]:
        with sqlite3.connect(self.db_path) as conn:
            rows = conn.execute(
                """
                SELECT step, topic, prompt, difficulty, correct, attempts_used,
                       response_time_seconds, bkt_mastery_after
                FROM interactions
                WHERE session_id = ?
                ORDER BY step DESC
                """,
                (session_id,),
            ).fetchall()
        return [
            {
                "step": int(r[0]),
                "topic": str(r[1]),
                "prompt": str(r[2]),
                "difficulty": int(r[3]),
                "correct": bool(r[4]),
                "attempts_used": int(r[5]),
                "response_time_seconds": float(r[6]),
                "bkt_mastery_after": float(r[7]),
            }
            for r in rows
        ]
