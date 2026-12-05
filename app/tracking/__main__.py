"""CLI for Phase 5: train DQN, log to MLflow, and register the model."""

from __future__ import annotations

import argparse
from dataclasses import replace

from app.tracking.mlflow_tracker import MLflowConfig, log_training_run
from app.training.config import load_experiment_config
from app.training.pipeline import run_training


def main() -> None:
    parser = argparse.ArgumentParser(description="Train DQN and log run/model to MLflow.")
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--output-dir", default=None)
    parser.add_argument("--episodes", type=int, default=None)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--tracking-uri", default="file:./mlruns")
    parser.add_argument("--experiment-name", default="eduadapt-rl")
    parser.add_argument("--model-name", default="eduadapt-dqn")
    parser.add_argument("--no-register", action="store_true")
    args = parser.parse_args()

    cfg = load_experiment_config(args.config)
    if args.episodes is not None:
        cfg = replace(cfg, training=replace(cfg.training, num_episodes=args.episodes))
    if args.seed is not None:
        cfg = replace(
            cfg,
            agent=replace(cfg.agent, seed=args.seed),
            training=replace(cfg.training, seed=args.seed),
        )

    result = run_training(cfg, output_dir=args.output_dir)
    mlflow_cfg = MLflowConfig(
        tracking_uri=args.tracking_uri,
        experiment_name=args.experiment_name,
        registered_model_name=args.model_name,
    )
    info = log_training_run(result, cfg, mlflow_cfg, register_model=not args.no_register)
    print(
        f"MLflow run logged: run_id={info.run_id}, tracking_uri={info.tracking_uri}\n"
        f"  registered_model={info.registered_model_name}, version={info.model_version}\n"
        "Synthetic simulation — not evidence of real learning outcomes."
    )


if __name__ == "__main__":
    main()
