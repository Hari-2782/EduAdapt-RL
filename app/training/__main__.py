"""CLI entry point for Phase 3 DQN training: ``python -m app.training``."""

from __future__ import annotations

import argparse
from dataclasses import replace

from app.training.config import load_experiment_config
from app.training.pipeline import run_training


def main() -> None:
    parser = argparse.ArgumentParser(description="Train a DQN agent on synthetic EduAdaptEnv.")
    parser.add_argument("--config", default="configs/default.yaml", help="Path to YAML config.")
    parser.add_argument("--output-dir", default=None, help="Override output directory.")
    parser.add_argument("--episodes", type=int, default=None, help="Override num_episodes.")
    parser.add_argument("--seed", type=int, default=None, help="Override training & agent seed.")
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
    fe = result.final_eval
    print(
        f"Training complete ({cfg.training.num_episodes} episodes) -> {result.output_dir}\n"
        f"  best_eval_return={result.best_eval_return:.3f}\n"
        f"  final_eval: return={fe.mean_return:.3f}±{fe.std_return:.3f}, "
        f"mastery_gain={fe.mean_mastery_gain:+.3f}, success={fe.success_rate:.1%}, "
        f"disengaged={fe.disengagement_rate:.1%}\n"
        "Synthetic simulation — not evidence of real learning outcomes."
    )


if __name__ == "__main__":
    main()
