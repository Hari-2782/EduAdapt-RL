"""Pydantic request/response schemas for the EduAdapt RL inference API."""

from __future__ import annotations

import math

import numpy as np
from pydantic import BaseModel, Field, field_validator

DIFFICULTY_LABELS: tuple[str, ...] = ("very_easy", "easy", "medium", "hard", "very_hard")
SYNTHETIC_DISCLAIMER = (
    "Model trained on synthetic student simulation data; not validated for real-world education."
)


class RecommendationRequest(BaseModel):
    """Normalized observable student state (matches ``OBSERVATION_FEATURES``)."""

    estimated_mastery: float = Field(..., ge=0.0, le=1.0, description="Elo mastery estimate [0, 1]")
    recent_accuracy: float = Field(..., ge=0.0, le=1.0, description="Recent accuracy [0, 1]")
    normalized_response_time: float = Field(
        ..., ge=0.0, le=1.0, description="Response time / max_time [0, 1]"
    )
    previous_difficulty: float = Field(
        ..., ge=0.0, le=1.0, description="Previous difficulty action / 4 [0, 1]"
    )
    consecutive_incorrect: float = Field(
        ..., ge=0.0, le=1.0, description="Capped failure streak [0, 1]"
    )
    previous_attempts: float = Field(
        ..., ge=0.0, le=1.0, description="Normalized attempts used [0, 1]"
    )

    @field_validator("*")
    @classmethod
    def check_finite(cls, v: float) -> float:
        if not math.isfinite(v):
            raise ValueError("Observation feature must be finite")
        return float(v)

    def to_observation(self) -> np.ndarray:
        return np.array(
            [
                self.estimated_mastery,
                self.recent_accuracy,
                self.normalized_response_time,
                self.previous_difficulty,
                self.consecutive_incorrect,
                self.previous_attempts,
            ],
            dtype=np.float32,
        )


class RecommendationResponse(BaseModel):
    """Recommended exercise difficulty and Q-value diagnostics."""

    action: int = Field(..., ge=0, le=4)
    difficulty_label: str
    q_values: list[float]
    model_source: str
    synthetic_disclaimer: str = SYNTHETIC_DISCLAIMER


class HealthResponse(BaseModel):
    status: str
    model_loaded: bool
    model_source: str | None


class ModelInfoResponse(BaseModel):
    model_loaded: bool
    model_source: str | None
    observation_features: list[str]
    action_labels: dict[int, str]
    synthetic_disclaimer: str = SYNTHETIC_DISCLAIMER


class TutorAnswerRequest(BaseModel):
    """Submitted answer from a real client during a tutoring session."""

    session_id: str = Field(..., min_length=1)
    answer: int | None = None
    response_time_seconds: float = Field(default=5.0, ge=0.0, le=3600.0)
    give_up: bool = False


class TutorHintRequest(BaseModel):
    """Request a hint for the current exercise in a tutoring session."""

    session_id: str = Field(..., min_length=1)


class AssessmentSubmitRequest(BaseModel):
    """Submitted answers for a 4-topic pre-test, post-test, or retention test."""

    assessment_id: str = Field(..., min_length=1)
    answers: dict[str, int | None]
