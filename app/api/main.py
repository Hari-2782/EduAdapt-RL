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
    HealthResponse,
    ModelInfoResponse,
    RecommendationRequest,
    RecommendationResponse,
)
from app.api.service import ModelService
from app.rl.environment import OBSERVATION_FEATURES, EduAdaptEnv

_INDEX_HTML = Path(__file__).parent / "static" / "index.html"


def create_app(service: ModelService | None = None) -> FastAPI:
    """Create and configure the FastAPI inference application."""
    state: dict[str, ModelService] = {}
    monitor = InferenceMonitor()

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

    return application


app = create_app()
