"""Pre-test, post-test, and delayed-retention assessment engine with SQLite storage."""

from __future__ import annotations

import json
import sqlite3
import uuid
from dataclasses import dataclass
from pathlib import Path

from app.knowledge.bkt import TOPICS
from app.tutor.exercises import MathExercise, generate_exercise

ASSESSMENT_PHASES: tuple[str, ...] = ("pre_test", "post_test", "retention_test")


@dataclass(frozen=True)
class AssessmentQuiz:
    assessment_id: str
    session_id: str
    phase: str
    questions: tuple[MathExercise, ...]


class AssessmentStore:
    """Manages pre-tests, post-tests, and delayed retention assessments."""

    def __init__(self, db_path: str | Path = "data/client_sessions.db") -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._active: dict[str, AssessmentQuiz] = {}
        self._init_db()

    def _init_db(self) -> None:
        with sqlite3.connect(self.db_path) as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS assessments (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    assessment_id TEXT NOT NULL,
                    session_id TEXT NOT NULL,
                    phase TEXT NOT NULL,
                    score REAL NOT NULL,
                    topic_scores_json TEXT NOT NULL,
                    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
                )
                """
            )

    def start_quiz(self, session_id: str, phase: str, difficulty: int = 2) -> AssessmentQuiz:
        if phase not in ASSESSMENT_PHASES:
            raise ValueError(f"Unknown phase {phase!r}. Valid: {ASSESSMENT_PHASES}")
        questions = tuple(generate_exercise(difficulty=difficulty, topic=t) for t in TOPICS)
        quiz = AssessmentQuiz(
            assessment_id=uuid.uuid4().hex[:10],
            session_id=session_id,
            phase=phase,
            questions=questions,
        )
        self._active[quiz.assessment_id] = quiz
        return quiz

    def submit_quiz(self, assessment_id: str, answers: dict[str, int | None]) -> dict[str, object]:
        quiz = self._active.pop(assessment_id, None)
        if quiz is None:
            raise KeyError(f"Assessment {assessment_id!r} not found or already submitted")

        topic_scores: dict[str, float] = {}
        details: list[dict[str, object]] = []
        correct_total = 0
        for q in quiz.questions:
            given = answers.get(q.topic)
            is_correct = given is not None and int(given) == q.answer
            if is_correct:
                correct_total += 1
            topic_scores[q.topic] = 1.0 if is_correct else 0.0
            details.append(
                {
                    "topic": q.topic,
                    "prompt": q.prompt,
                    "given": given,
                    "correct_answer": q.answer,
                    "correct": is_correct,
                }
            )

        score = correct_total / len(quiz.questions)
        with sqlite3.connect(self.db_path) as conn:
            conn.execute(
                """
                INSERT INTO assessments (assessment_id, session_id, phase, score, topic_scores_json)
                VALUES (?, ?, ?, ?, ?)
                """,
                (
                    quiz.assessment_id,
                    quiz.session_id,
                    quiz.phase,
                    score,
                    json.dumps(topic_scores),
                ),
            )
            rows = conn.execute(
                "SELECT phase, score FROM assessments WHERE session_id = ? ORDER BY id ASC",
                (quiz.session_id,),
            ).fetchall()

        by_phase = {str(r[0]): float(r[1]) for r in rows}
        gain = (
            by_phase["post_test"] - by_phase["pre_test"]
            if "pre_test" in by_phase and "post_test" in by_phase
            else None
        )
        return {
            "assessment_id": quiz.assessment_id,
            "session_id": quiz.session_id,
            "phase": quiz.phase,
            "score": score,
            "correct_count": correct_total,
            "total_questions": len(quiz.questions),
            "topic_scores": topic_scores,
            "details": details,
            "phase_summary": by_phase,
            "pre_to_post_gain": gain,
        }
