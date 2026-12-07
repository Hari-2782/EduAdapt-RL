"""Model loading and inference service for FastAPI."""

from __future__ import annotations

import os
from pathlib import Path

import torch
from torch import nn

from app.agent.dqn import DQNAgent
from app.api.schemas import DIFFICULTY_LABELS, RecommendationRequest, RecommendationResponse


class ModelService:
    """Wraps a loaded PyTorch Q-network for thread-safe inference."""

    def __init__(self, model: nn.Module | None = None, model_source: str | None = None) -> None:
        self._model = model
        self._model_source = model_source

    @property
    def is_loaded(self) -> bool:
        return self._model is not None

    @property
    def model_source(self) -> str | None:
        return self._model_source

    @classmethod
    def from_checkpoint(cls, path: str | Path) -> ModelService:
        ckpt_path = Path(path)
        agent = DQNAgent.load_checkpoint(ckpt_path)
        agent.q_net.eval()
        return cls(model=agent.q_net, model_source=f"checkpoint:{ckpt_path}")

    @classmethod
    def from_mlflow(
        cls,
        model_name: str = "eduadapt-dqn",
        version: str | int = "latest",
        tracking_uri: str = "file:./mlruns",
    ) -> ModelService:
        from app.tracking.mlflow_tracker import load_registered_q_network

        net = load_registered_q_network(
            model_name=model_name, version=version, tracking_uri=tracking_uri
        )
        return cls(model=net, model_source=f"mlflow:{model_name}/{version}")

    @classmethod
    def from_env(cls) -> ModelService:
        """Load model from ``EDUADAPT_CHECKPOINT`` or ``EDUADAPT_MLFLOW_MODEL`` if set."""
        ckpt = os.environ.get("EDUADAPT_CHECKPOINT")
        if ckpt:
            return cls.from_checkpoint(ckpt)

        mlflow_model = os.environ.get("EDUADAPT_MLFLOW_MODEL")
        if mlflow_model:
            version = os.environ.get("EDUADAPT_MLFLOW_VERSION", "latest")
            uri = os.environ.get("EDUADAPT_MLFLOW_URI", "file:./mlruns")
            return cls.from_mlflow(model_name=mlflow_model, version=version, tracking_uri=uri)

        return cls(model=None, model_source=None)

    def recommend(self, request: RecommendationRequest) -> RecommendationResponse:
        if self._model is None or self._model_source is None:
            raise RuntimeError("No model loaded")

        obs = request.to_observation()
        obs_t = torch.as_tensor(obs, dtype=torch.float32).unsqueeze(0)
        with torch.no_grad():
            q_tensor = self._model(obs_t).squeeze(0)

        q_values = [float(v) for v in q_tensor.tolist()]
        action = int(torch.argmax(q_tensor).item())
        return RecommendationResponse(
            action=action,
            difficulty_label=DIFFICULTY_LABELS[action],
            q_values=q_values,
            model_source=self._model_source,
        )
