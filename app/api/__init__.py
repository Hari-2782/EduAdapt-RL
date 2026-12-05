"""FastAPI inference service."""

from app.api.main import app, create_app
from app.api.schemas import (
    DIFFICULTY_LABELS,
    HealthResponse,
    ModelInfoResponse,
    RecommendationRequest,
    RecommendationResponse,
)
from app.api.service import ModelService

__all__ = [
    "DIFFICULTY_LABELS",
    "HealthResponse",
    "ModelInfoResponse",
    "ModelService",
    "RecommendationRequest",
    "RecommendationResponse",
    "app",
    "create_app",
]
