"""FastAPI application for adaptive difficulty recommendation inference."""

from __future__ import annotations

import time
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from dataclasses import asdict
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse, PlainTextResponse

from app.api.monitoring import InferenceMonitor
from app.api.schemas import (
    DIFFICULTY_LABELS,
    AssessmentSubmitRequest,
    HealthResponse,
    ModelInfoResponse,
    RecommendationRequest,
    RecommendationResponse,
    TutorAnswerRequest,
    TutorHintRequest,
)
from app.api.service import ModelService
from app.assessment import AssessmentStore
from app.rl.environment import OBSERVATION_FEATURES, EduAdaptEnv
from app.tutor.session import SessionStore

_INDEX_HTML = Path(__file__).parent / "static" / "index.html"


def create_app(
    service: ModelService | None = None,
    session_db_path: str | Path = "data/client_sessions.db",
) -> FastAPI:
    """Create and configure the FastAPI inference application."""
    state: dict[str, Any] = {}
    monitor = InferenceMonitor()
    session_store = SessionStore(db_path=session_db_path)
    assessment_store = AssessmentStore(db_path=session_db_path)

    @asynccontextmanager
    async def lifespan(_app: FastAPI) -> AsyncIterator[None]:
        state["service"] = service if service is not None else ModelService.from_env()
        yield

    application = FastAPI(
        title="EduAdapt RL Inference API",
        version="0.1.0",
        description=(
            "Serves difficulty recommendations from a trained DQN policy "
            "(synthetic student simulation only)."
        ),
        lifespan=lifespan,
    )

    def _get_service() -> ModelService:
        return state.get("service") or ModelService()

    @application.get("/", include_in_schema=False, response_class=HTMLResponse)
    def root() -> HTMLResponse:
        return HTMLResponse(_INDEX_HTML.read_text(encoding="utf-8"))

    def _recommend_from_obs(svc: ModelService, obs_list: list[float]) -> RecommendationResponse:
        req = RecommendationRequest(**dict(zip(OBSERVATION_FEATURES, obs_list, strict=True)))
        start = time.perf_counter()
        rec = svc.recommend(req)
        monitor.record_success(
            rec.difficulty_label, (time.perf_counter() - start) * 1000.0, obs_list
        )
        return rec

    @application.post("/tutor/start")
    def tutor_start(topic: str = "auto") -> dict[str, Any]:
        svc = _get_service()
        if not svc.is_loaded:
            raise HTTPException(
                status_code=503,
                detail="Model not loaded. Set EDUADAPT_CHECKPOINT or EDUADAPT_MLFLOW_MODEL.",
            )
        try:
            sess = session_store.create_session(topic=topic)
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        obs = sess.to_observation().tolist()
        rec = _recommend_from_obs(svc, obs)
        ex = sess.start_exercise(rec.action)
        return {
            "session_id": sess.session_id,
            "step": sess.step_count + 1,
            "estimated_mastery": sess.est_mastery,
            "topic_mastery": sess.knowledge.snapshot(),
            "recent_accuracy": sess.recent_accuracy,
            "consecutive_incorrect": sess.consecutive_incorrect,
            "q_values": rec.q_values,
            "model_source": rec.model_source,
            "exercise": {
                "exercise_id": ex.exercise_id,
                "topic": ex.topic,
                "difficulty": ex.difficulty,
                "difficulty_label": ex.difficulty_label,
                "prompt": ex.prompt,
                "attempts_left": sess.config.simulator.max_attempts,
            },
        }

    @application.get("/tutor/session/{session_id}")
    def tutor_get_session(session_id: str) -> dict[str, Any]:
        svc = _get_service()
        sess = session_store.get(session_id)
        if sess is None or sess.current_exercise is None:
            raise HTTPException(status_code=404, detail="Session not found or expired")
        obs = sess.to_observation().tolist()
        q_values = (
            svc.recommend(
                RecommendationRequest(**dict(zip(OBSERVATION_FEATURES, obs, strict=True)))
            ).q_values
            if svc.is_loaded
            else []
        )
        ex = sess.current_exercise
        return {
            "session_id": sess.session_id,
            "selected_topic": sess.selected_topic,
            "step": sess.step_count + 1,
            "estimated_mastery": sess.est_mastery,
            "topic_mastery": sess.knowledge.snapshot(),
            "recent_accuracy": sess.recent_accuracy,
            "consecutive_incorrect": sess.consecutive_incorrect,
            "q_values": q_values,
            "history": session_store.get_history(session_id),
            "exercise": {
                "exercise_id": ex.exercise_id,
                "topic": ex.topic,
                "difficulty": ex.difficulty,
                "difficulty_label": ex.difficulty_label,
                "prompt": ex.prompt,
                "attempts_left": sess.config.simulator.max_attempts - sess.current_attempts,
            },
        }

    @application.post("/tutor/hint")
    def tutor_hint(payload: TutorHintRequest) -> dict[str, Any]:
        sess = session_store.get(payload.session_id)
        if sess is None:
            raise HTTPException(status_code=404, detail="Session not found")
        if sess.current_exercise is None:
            raise HTTPException(status_code=400, detail="No active exercise in session")
        ex = sess.current_exercise
        return {
            "session_id": sess.session_id,
            "exercise_id": ex.exercise_id,
            "topic": ex.topic,
            "difficulty_label": ex.difficulty_label,
            "hint": ex.hint,
        }

    @application.post("/tutor/answer")
    def tutor_answer(payload: TutorAnswerRequest) -> dict[str, Any]:
        svc = _get_service()
        if not svc.is_loaded:
            raise HTTPException(
                status_code=503,
                detail="Model not loaded. Set EDUADAPT_CHECKPOINT or EDUADAPT_MLFLOW_MODEL.",
            )
        sess = session_store.get(payload.session_id)
        if sess is None:
            raise HTTPException(status_code=404, detail="Session not found")
        if sess.current_exercise is None:
            raise HTTPException(status_code=400, detail="No active exercise in session")

        outcome = sess.submit_answer(
            payload.answer, payload.response_time_seconds, give_up=payload.give_up
        )
        if not outcome["finished_exercise"]:
            return {
                **outcome,
                "session_id": sess.session_id,
                "estimated_mastery": sess.est_mastery,
                "topic_mastery": sess.knowledge.snapshot(),
                "recent_accuracy": sess.recent_accuracy,
                "consecutive_incorrect": sess.consecutive_incorrect,
            }

        session_store.log_interaction(
            session=sess,
            topic=str(outcome["topic"]),
            difficulty=int(outcome["difficulty"]),
            prompt=str(outcome["prompt"]),
            correct=bool(outcome["correct"]),
            attempts_used=int(outcome["attempts_used"]),
            response_time_seconds=payload.response_time_seconds,
            bkt_mastery_after=float(outcome["bkt_mastery_after"]),
        )
        obs = sess.to_observation().tolist()
        rec = _recommend_from_obs(svc, obs)
        next_ex = sess.start_exercise(rec.action)
        return {
            **outcome,
            "session_id": sess.session_id,
            "step": sess.step_count + 1,
            "estimated_mastery": sess.est_mastery,
            "topic_mastery": sess.knowledge.snapshot(),
            "recent_accuracy": sess.recent_accuracy,
            "consecutive_incorrect": sess.consecutive_incorrect,
            "q_values": rec.q_values,
            "model_source": rec.model_source,
            "next_exercise": {
                "exercise_id": next_ex.exercise_id,
                "topic": next_ex.topic,
                "difficulty": next_ex.difficulty,
                "difficulty_label": next_ex.difficulty_label,
                "prompt": next_ex.prompt,
                "attempts_left": sess.config.simulator.max_attempts,
            },
        }

    @application.post("/simulate/start", include_in_schema=False)
    def simulate_start(profile: str = "intermediate", seed: int = 0) -> dict[str, Any]:
        env = EduAdaptEnv()
        try:
            obs, info = env.reset(seed=seed, options={"profile": profile})
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        state["sim"] = {
            "env": env,
            "obs": obs,
            "done": False,
            "total_return": 0.0,
        }
        return {
            "profile": info["profile"],
            "true_mastery": float(info["eval"]["true_mastery"]),
            "observation": [float(x) for x in obs],
        }

    @application.post("/simulate/step", include_in_schema=False)
    def simulate_step() -> dict[str, Any]:
        svc = _get_service()
        if not svc.is_loaded:
            raise HTTPException(
                status_code=503,
                detail="Model not loaded. Set EDUADAPT_CHECKPOINT or EDUADAPT_MLFLOW_MODEL.",
            )
        sim = state.get("sim")
        if not sim or sim["done"]:
            raise HTTPException(status_code=400, detail="No active session; call /simulate/start.")
        obs = sim["obs"]
        req = RecommendationRequest(**dict(zip(OBSERVATION_FEATURES, obs.tolist(), strict=True)))
        start = time.perf_counter()
        rec = svc.recommend(req)
        monitor.record_success(
            rec.difficulty_label, (time.perf_counter() - start) * 1000.0, obs.tolist()
        )
        next_obs, reward, terminated, truncated, info = sim["env"].step(rec.action)
        sim["obs"] = next_obs
        sim["done"] = terminated or truncated
        sim["total_return"] += float(reward)
        return {
            "step": info["step"],
            "action": rec.action,
            "difficulty_label": rec.difficulty_label,
            "correct": info["correct"],
            "reward": float(reward),
            "total_return": float(sim["total_return"]),
            "terminated": terminated,
            "truncated": truncated,
            "estimated_mastery": float(next_obs[0]),
            "true_mastery": float(info["eval"]["true_mastery"]),
        }

    @application.get("/health", response_model=HealthResponse)
    def health() -> HealthResponse:
        svc = _get_service()
        return HealthResponse(
            status="ok",
            model_loaded=svc.is_loaded,
            model_source=svc.model_source,
        )

    @application.get("/model-info", response_model=ModelInfoResponse)
    def model_info() -> ModelInfoResponse:
        svc = _get_service()
        return ModelInfoResponse(
            model_loaded=svc.is_loaded,
            model_source=svc.model_source,
            observation_features=list(OBSERVATION_FEATURES),
            action_labels=dict(enumerate(DIFFICULTY_LABELS)),
        )

    @application.post("/recommend", response_model=RecommendationResponse)
    def recommend(request: RecommendationRequest) -> RecommendationResponse:
        start = time.perf_counter()
        svc = _get_service()
        if not svc.is_loaded:
            monitor.record_error("model_not_loaded", (time.perf_counter() - start) * 1000.0)
            raise HTTPException(
                status_code=503,
                detail="Model not loaded. Set EDUADAPT_CHECKPOINT or EDUADAPT_MLFLOW_MODEL.",
            )
        resp = svc.recommend(request)
        latency_ms = (time.perf_counter() - start) * 1000.0
        monitor.record_success(
            resp.difficulty_label,
            latency_ms,
            request.to_observation().tolist(),
        )
        return resp

    @application.get("/metrics")
    def metrics() -> dict[str, object]:
        return asdict(monitor.snapshot())

    @application.get("/metrics/prometheus", response_class=PlainTextResponse)
    def metrics_prometheus() -> str:
        return monitor.to_prometheus_text()

    @application.post("/assessment/start")
    def assessment_start(
        session_id: str = "default", phase: str = "pre_test", difficulty: int = 2
    ) -> dict[str, Any]:
        try:
            quiz = assessment_store.start_quiz(
                session_id=session_id, phase=phase, difficulty=difficulty
            )
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        return {
            "assessment_id": quiz.assessment_id,
            "session_id": quiz.session_id,
            "phase": quiz.phase,
            "questions": [
                {
                    "topic": q.topic,
                    "difficulty_label": q.difficulty_label,
                    "prompt": q.prompt,
                }
                for q in quiz.questions
            ],
        }

    @application.post("/assessment/submit")
    def assessment_submit(payload: AssessmentSubmitRequest) -> dict[str, Any]:
        try:
            return assessment_store.submit_quiz(payload.assessment_id, payload.answers)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

    return application


app = create_app()
