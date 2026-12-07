"""MLflow experiment tracking and Model Registry integration for EduAdapt RL."""

from __future__ import annotations

import contextlib
import json
import os
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import mlflow
import mlflow.pytorch
import numpy as np
from mlflow.tracking import MlflowClient
from torch import nn

from app.agent.dqn import DQNAgent
from app.evaluation.evaluator import PolicyEvalReport
from app.training.config import ExperimentConfig
from app.training.pipeline import TrainingResult


@dataclass(frozen=True)
class MLflowConfig:
    """Configuration for local or remote MLflow tracking and model registry."""

    tracking_uri: str = "file:./mlruns"
    experiment_name: str = "eduadapt-rl"
    registered_model_name: str = "eduadapt-dqn"
    run_name: str | None = None

    def __post_init__(self) -> None:
        if not self.tracking_uri.strip():
            raise ValueError("tracking_uri must be non-empty")
        if not self.experiment_name.strip():
            raise ValueError("experiment_name must be non-empty")
        if not self.registered_model_name.strip():
            raise ValueError("registered_model_name must be non-empty")


@dataclass(frozen=True)
class MLflowRunInfo:
    """Metadata returned after logging a run to MLflow."""

    run_id: str
    experiment_id: str
    tracking_uri: str
    registered_model_name: str | None
    model_version: str | None


def _flatten_dict(data: dict[str, Any], prefix: str = "") -> dict[str, Any]:
    flat: dict[str, Any] = {}
    for key, val in data.items():
        full_key = f"{prefix}.{key}" if prefix else str(key)
        if isinstance(val, dict):
            flat.update(_flatten_dict(val, full_key))
        elif isinstance(val, (list, tuple)):
            flat[full_key] = json.dumps(list(val))
        else:
            flat[full_key] = val
    return flat


def flatten_config(config: ExperimentConfig) -> dict[str, Any]:
    """Flatten ``ExperimentConfig`` into dot-separated MLflow parameters."""
    return _flatten_dict(asdict(config))


def _prepare_tracking_uri(tracking_uri: str) -> None:
    if tracking_uri.startswith("sqlite:///"):
        db_path = Path(tracking_uri.removeprefix("sqlite:///"))
        db_path.parent.mkdir(parents=True, exist_ok=True)
    elif tracking_uri.startswith("file:") or "://" not in tracking_uri:
        os.environ.setdefault("MLFLOW_ALLOW_FILE_STORE", "true")


def log_training_run(
    result: TrainingResult,
    config: ExperimentConfig,
    mlflow_cfg: MLflowConfig | None = None,
    *,
    register_model: bool = True,
    eval_reports: dict[str, PolicyEvalReport] | None = None,
) -> MLflowRunInfo:
    """Log training parameters, metrics, artifacts, and register the best Q-network."""
    cfg = mlflow_cfg or MLflowConfig()
    _prepare_tracking_uri(cfg.tracking_uri)
    mlflow.set_tracking_uri(cfg.tracking_uri)
    mlflow.set_experiment(cfg.experiment_name)

    with mlflow.start_run(run_name=cfg.run_name) as run:
        run_id = run.info.run_id
        exp_id = run.info.experiment_id

        mlflow.set_tag("synthetic", "true")
        mlflow.log_params(flatten_config(config))

        for line in result.metrics_path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            record = json.loads(line)
            ep = int(record["episode"])
            if record["type"] == "train":
                metrics: dict[str, float] = {
                    "train/total_reward": float(record["total_reward"]),
                    "train/steps": float(record["steps"]),
                    "train/epsilon": float(record["epsilon"]),
                }
                if record.get("mean_loss") is not None:
                    metrics["train/mean_loss"] = float(record["mean_loss"])
                mlflow.log_metrics(metrics, step=ep)
            elif record["type"] == "eval":
                mlflow.log_metrics(
                    {
                        "eval/mean_return": float(record["mean_return"]),
                        "eval/std_return": float(record["std_return"]),
                        "eval/mean_mastery_gain": float(record["mean_mastery_gain"]),
                        "eval/mean_steps": float(record["mean_steps"]),
                        "eval/disengagement_rate": float(record["disengagement_rate"]),
                        "eval/success_rate": float(record["success_rate"]),
                    },
                    step=ep,
                )

        fe = result.final_eval
        mlflow.log_metrics(
            {
                "summary/best_eval_return": float(result.best_eval_return),
                "summary/final_mean_return": float(fe.mean_return),
                "summary/final_mastery_gain": float(fe.mean_mastery_gain),
                "summary/final_success_rate": float(fe.success_rate),
                "summary/final_disengagement_rate": float(fe.disengagement_rate),
            }
        )

        if eval_reports:
            for name, report in eval_reports.items():
                mlflow.log_metrics(
                    {
                        f"baseline/{name}/return_mean": report.total_return.mean,
                        f"baseline/{name}/mastery_gain_mean": report.mastery_gain.mean,
                        f"baseline/{name}/disengagement_rate": report.disengagement_rate.mean,
                    }
                )
            mlflow.log_dict(
                {name: asdict(rep) for name, rep in eval_reports.items()},
                "baseline_comparison.json",
            )

        mlflow.log_artifact(str(result.output_dir / "config_snapshot.json"))
        mlflow.log_artifact(str(result.summary_path))
        mlflow.log_artifact(str(result.metrics_path))
        mlflow.log_artifact(str(result.best_checkpoint), artifact_path="checkpoints")
        mlflow.log_artifact(str(result.latest_checkpoint), artifact_path="checkpoints")

        best_agent = DQNAgent.load_checkpoint(result.best_checkpoint)
        best_agent.q_net.eval()
        reg_name = cfg.registered_model_name if register_model else None
        input_example = np.zeros((1, config.agent.obs_dim), dtype=np.float32)
        mlflow.pytorch.log_model(
            best_agent.q_net,
            artifact_path="q_network",
            input_example=input_example,
            registered_model_name=reg_name,
        )

    model_version: str | None = None
    if register_model:
        client = MlflowClient(tracking_uri=cfg.tracking_uri)
        versions = client.search_model_versions(f"run_id='{run_id}'")
        if versions:
            model_version = str(max(int(v.version) for v in versions))

    return MLflowRunInfo(
        run_id=run_id,
        experiment_id=exp_id,
        tracking_uri=cfg.tracking_uri,
        registered_model_name=cfg.registered_model_name if register_model else None,
        model_version=model_version,
    )


def load_registered_q_network(
    model_name: str = "eduadapt-dqn",
    version: str | int = "latest",
    tracking_uri: str = "file:./mlruns",
) -> nn.Module:
    """Load a registered PyTorch Q-network from the MLflow Model Registry."""
    _prepare_tracking_uri(tracking_uri)
    mlflow.set_tracking_uri(tracking_uri)
    resolved = str(version)
    if resolved == "latest":
        client = MlflowClient(tracking_uri=tracking_uri)
        versions = client.search_model_versions(f"name='{model_name}'")
        if not versions:
            raise ValueError(f"No registered versions found for model {model_name!r}")
        resolved = str(max(int(v.version) for v in versions))

    model = mlflow.pytorch.load_model(f"models:/{model_name}/{resolved}")
    with contextlib.suppress(NotImplementedError):
        model.eval()
    return model
