import pytest
import torch
from mlflow.tracking import MlflowClient

from app.agent.dqn import DQNAgent, DQNConfig
from app.rl.environment import EnvConfig
from app.tracking import (
    MLflowConfig,
    flatten_config,
    load_registered_q_network,
    log_training_run,
)
from app.training.config import ExperimentConfig, TrainingConfig
from app.training.pipeline import run_training


def test_flatten_config():
    flat = flatten_config(ExperimentConfig())
    assert flat["env.max_steps"] == 30
    assert flat["agent.gamma"] == 0.99
    assert flat["training.num_episodes"] == 300
    assert isinstance(flat["agent.hidden_dims"], str)


def test_mlflow_config_validation():
    with pytest.raises(ValueError):
        MLflowConfig(tracking_uri="  ")
    with pytest.raises(ValueError):
        MLflowConfig(experiment_name="")
    with pytest.raises(ValueError):
        MLflowConfig(registered_model_name="")


def test_log_training_run_and_registry_roundtrip(tmp_path):
    cfg = ExperimentConfig(
        env=EnvConfig(max_steps=6),
        agent=DQNConfig(
            batch_size=4,
            buffer_capacity=32,
            min_replay_size=8,
            target_update_interval=5,
            epsilon_decay_steps=20,
            seed=0,
        ),
        training=TrainingConfig(
            num_episodes=4,
            eval_interval=2,
            eval_episodes=2,
            seed=0,
            eval_seed=100,
        ),
    )
    train_res = run_training(cfg, output_dir=tmp_path / "run")

    store_uri = (tmp_path / "mlruns").resolve().as_uri()
    m_cfg = MLflowConfig(
        tracking_uri=store_uri,
        experiment_name="test-eduadapt",
        registered_model_name="test-dqn",
    )
    info = log_training_run(train_res, cfg, m_cfg, register_model=True)
    assert info.model_version == "1"

    client = MlflowClient(tracking_uri=store_uri)
    run = client.get_run(info.run_id)
    assert run.data.tags["synthetic"] == "true"
    assert "summary/best_eval_return" in run.data.metrics
    assert "env.max_steps" in run.data.params

    # Registered model loads and produces identical Q-values to best.pt
    loaded_net = load_registered_q_network(
        model_name="test-dqn", version="latest", tracking_uri=store_uri
    )
    best_agent = DQNAgent.load_checkpoint(train_res.best_checkpoint)
    sample_obs = torch.full((1, 6), 0.5, dtype=torch.float32)
    with torch.no_grad():
        torch.testing.assert_close(loaded_net(sample_obs), best_agent.q_net(sample_obs))
