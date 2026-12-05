"""Reproducible DQN training pipeline, diagnostics, and checkpoint management."""

from __future__ import annotations

import json
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np

from app.agent.dqn import DQNAgent, EpisodeMetrics
from app.rl.environment import EduAdaptEnv
from app.training.config import ExperimentConfig


@dataclass(frozen=True)
class EvalSummary:
    """Greedy evaluation rollout diagnostics (synthetic simulator)."""

    mean_return: float
    std_return: float
    mean_mastery_gain: float
    mean_steps: float
    disengagement_rate: float
    success_rate: float


@dataclass(frozen=True)
class TrainingResult:
    """Artifacts and final metrics produced by ``run_training``."""

    output_dir: Path
    best_checkpoint: Path
    latest_checkpoint: Path
    metrics_path: Path
    summary_path: Path
    best_eval_return: float
    final_eval: EvalSummary
    train_history: list[EpisodeMetrics]


def evaluate_policy(
    env: EduAdaptEnv,
    agent: DQNAgent,
    num_episodes: int,
    *,
    seed: int,
) -> EvalSummary:
    """Run ``num_episodes`` greedy rollouts and aggregate diagnostic metrics."""
    if num_episodes < 1:
        raise ValueError(f"num_episodes must be >= 1, got {num_episodes!r}")

    returns: list[float] = []
    gains: list[float] = []
    steps_list: list[int] = []
    disengaged_count = 0
    total_correct = 0
    total_exercises = 0

    for ep in range(num_episodes):
        obs, info = env.reset(seed=seed + ep)
        start_mastery = float(info["eval"]["true_mastery"])
        ep_return = 0.0
        ep_steps = 0
        terminated = False
        truncated = False
        end_mastery = start_mastery

        while not (terminated or truncated):
            action = agent.select_action(obs, evaluate=True)
            obs, reward, terminated, truncated, info = env.step(action)
            ep_return += reward
            ep_steps += 1
            total_exercises += 1
            if info["correct"]:
                total_correct += 1
            end_mastery = float(info["eval"]["true_mastery"])

        if terminated:
            disengaged_count += 1
        returns.append(ep_return)
        gains.append(end_mastery - start_mastery)
        steps_list.append(ep_steps)

    return EvalSummary(
        mean_return=float(np.mean(returns)),
        std_return=float(np.std(returns)),
        mean_mastery_gain=float(np.mean(gains)),
        mean_steps=float(np.mean(steps_list)),
        disengagement_rate=float(disengaged_count / num_episodes),
        success_rate=float(total_correct / total_exercises) if total_exercises else 0.0,
    )


def run_training(
    config: ExperimentConfig,
    output_dir: str | Path | None = None,
) -> TrainingResult:
    """Execute a full training run with periodic evaluation and checkpointing."""
    out_dir = Path(output_dir or config.training.output_dir)
    ckpt_dir = out_dir / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    config_path = out_dir / "config_snapshot.json"
    with config_path.open("w", encoding="utf-8") as fh:
        json.dump(asdict(config), fh, indent=2)

    train_env = EduAdaptEnv(config.env)
    eval_env = EduAdaptEnv(config.env)
    agent = DQNAgent(config.agent)

    metrics_path = out_dir / "metrics.jsonl"
    best_ckpt = ckpt_dir / "best.pt"
    latest_ckpt = ckpt_dir / "latest.pt"

    t_cfg = config.training
    train_history: list[EpisodeMetrics] = []
    best_eval_return = float("-inf")
    final_eval: EvalSummary | None = None
    start_time = time.perf_counter()

    with metrics_path.open("w", encoding="utf-8") as mf:
        for ep in range(1, t_cfg.num_episodes + 1):
            obs, _ = train_env.reset(seed=t_cfg.seed + ep - 1)
            total_reward = 0.0
            steps = 0
            losses: list[float] = []
            terminated = False
            truncated = False

            while not (terminated or truncated):
                action = agent.select_action(obs, evaluate=False)
                next_obs, reward, terminated, truncated, _ = train_env.step(action)
                agent.store_transition(obs, action, reward, next_obs, terminated)
                loss = agent.update()
                if loss is not None:
                    losses.append(loss)
                obs = next_obs
                total_reward += reward
                steps += 1

            ep_metrics = EpisodeMetrics(
                episode=ep,
                steps=steps,
                total_reward=float(total_reward),
                terminated=terminated,
                truncated=truncated,
                mean_loss=float(np.mean(losses)) if losses else None,
                epsilon=agent.epsilon,
            )
            train_history.append(ep_metrics)
            mf.write(json.dumps({"type": "train", **asdict(ep_metrics)}) + "\n")

            if ep % t_cfg.eval_interval == 0 or ep == t_cfg.num_episodes:
                eval_summary = evaluate_policy(
                    eval_env, agent, t_cfg.eval_episodes, seed=t_cfg.eval_seed
                )
                final_eval = eval_summary
                mf.write(json.dumps({"type": "eval", "episode": ep, **asdict(eval_summary)}) + "\n")
                agent.save_checkpoint(latest_ckpt)
                if eval_summary.mean_return >= best_eval_return:
                    best_eval_return = eval_summary.mean_return
                    agent.save_checkpoint(best_ckpt)

    assert final_eval is not None
    elapsed = time.perf_counter() - start_time
    summary_path = out_dir / "summary.json"
    summary_payload: dict[str, Any] = {
        "synthetic": True,
        "num_episodes": t_cfg.num_episodes,
        "env_steps": agent.env_steps,
        "grad_steps": agent.grad_steps,
        "best_eval_return": best_eval_return,
        "final_eval": asdict(final_eval),
        "elapsed_seconds": round(elapsed, 3),
    }
    with summary_path.open("w", encoding="utf-8") as fh:
        json.dump(summary_payload, fh, indent=2)

    return TrainingResult(
        output_dir=out_dir,
        best_checkpoint=best_ckpt,
        latest_checkpoint=latest_ckpt,
        metrics_path=metrics_path,
        summary_path=summary_path,
        best_eval_return=best_eval_return,
        final_eval=final_eval,
        train_history=train_history,
    )
