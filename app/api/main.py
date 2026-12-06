"""FastAPI application for adaptive difficulty recommendation inference."""

from __future__ import annotations

import time
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from dataclasses import asdict

from fastapi import FastAPI, HTTPException
from fastapi.responses import PlainTextResponse, RedirectResponse

from app.api.monitoring import InferenceMonitor
from app.api.schemas import (
    DIFFICULTY_LABELS,
    HealthResponse,
    ModelInfoResponse,
    RecommendationRequest,
    RecommendationResponse,
)
from app.api.service import ModelService
from app.rl.environment import OBSERVATION_FEATURES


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

    @application.get("/", include_in_schema=False)
    def root() -> RedirectResponse:
        return RedirectResponse(url="/docs")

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
