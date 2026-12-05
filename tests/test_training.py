import json
import math
from dataclasses import replace

import pytest

from app.agent.dqn import DQNAgent, DQNConfig
from app.rl.environment import EduAdaptEnv, EnvConfig
from app.training.config import ExperimentConfig, TrainingConfig, load_experiment_config
from app.training.pipeline import evaluate_policy, run_training


def test_load_default_yaml():
    cfg = load_experiment_config("configs/default.yaml")
    assert isinstance(cfg, ExperimentConfig)
    assert cfg.env.max_steps == 30
    assert cfg.agent.hidden_dims == (64, 64)
    assert cfg.training.num_episodes == 300


def test_load_config_errors(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_experiment_config(tmp_path / "missing.yaml")

    bad_section = tmp_path / "bad_section.yaml"
    bad_section.write_text("unknown_section:\n  x: 1\n", encoding="utf-8")
    with pytest.raises(ValueError, match="Unknown top-level"):
        load_experiment_config(bad_section)

    bad_key = tmp_path / "bad_key.yaml"
    bad_key.write_text("training:\n  bogus_key: 5\n", encoding="utf-8")
    with pytest.raises(ValueError, match="Unknown keys in 'training'"):
        load_experiment_config(bad_key)


def test_evaluate_policy_metrics():
    env = EduAdaptEnv(EnvConfig(max_steps=8))
    agent = DQNAgent(DQNConfig(seed=0))
    summary = evaluate_policy(env, agent, num_episodes=4, seed=100)
    assert math.isfinite(summary.mean_return)
    assert math.isfinite(summary.std_return) and summary.std_return >= 0.0
    assert 0.0 <= summary.disengagement_rate <= 1.0
    assert 0.0 <= summary.success_rate <= 1.0
    assert 1.0 <= summary.mean_steps <= 8.0


def test_run_training_artifacts_and_reproducibility(tmp_path):
    cfg = ExperimentConfig(
        env=EnvConfig(max_steps=8),
        agent=DQNConfig(
            batch_size=4,
            buffer_capacity=64,
            min_replay_size=8,
            target_update_interval=5,
            epsilon_decay_steps=40,
            seed=7,
        ),
        training=TrainingConfig(
            num_episodes=6,
            eval_interval=3,
            eval_episodes=3,
            seed=7,
            eval_seed=500,
        ),
    )

    res1 = run_training(cfg, output_dir=tmp_path / "run1")
    res2 = run_training(replace(cfg), output_dir=tmp_path / "run2")

    assert (res1.output_dir / "config_snapshot.json").is_file()
    assert res1.metrics_path.is_file()
    assert res1.summary_path.is_file()
    assert res1.best_checkpoint.is_file()
    assert res1.latest_checkpoint.is_file()

    lines = res1.metrics_path.read_text(encoding="utf-8").strip().splitlines()
    # 6 train records + 2 eval records (at episodes 3 and 6)
    assert len(lines) == 8

    s1 = json.loads(res1.summary_path.read_text(encoding="utf-8"))
    s2 = json.loads(res2.summary_path.read_text(encoding="utf-8"))
    assert s1["synthetic"] is True
    assert s1["best_eval_return"] == pytest.approx(s2["best_eval_return"])
    assert s1["final_eval"] == s2["final_eval"]

    # Best checkpoint loads cleanly
    loaded = DQNAgent.load_checkpoint(res1.best_checkpoint)
    assert loaded.env_steps == s1["env_steps"]
