# TODO

Legend: `[x]` verified by an actual run; `[~]` implemented, validation blocked; `[ ]` not done.

## Phase 1 — Simulator and Gymnasium environment

- [x] **T1 Project setup.** AC: `uv sync` / `uv pip install` works; no Phase 2+ deps. Verified: installed `gymnasium 1.4.0`, `numpy 2.5.5`, `pytest 9.2.0`, `ruff 0.17.6` into Python 3.12.10 `.venv`.
- [x] **T2 Profiles.** AC: 3 presets build; invalid values raise; same seed → same traits. Verified by `tests/test_student_profiles.py`.
- [x] **T3 Simulator.** AC: p ∈ [g, 1]; attempts in [1, K]; finite positive time; monotone in difficulty; reproducible. Verified by `tests/test_student_simulator.py`.
- [x] **T4 Learning dynamics.** AC: mastery in [0, 1] over grid; peak near target gap; give-up gives no gain. Verified by `tests/test_learning_dynamics.py`.
- [x] **T5 Reward.** AC: finite components; total = sum; weights scale terms; easy < productive. Verified by `tests/test_reward.py`.
- [x] **T6 Environment.** AC: contract types; obs in space and float32; truncation exactly at max_steps; invalid actions raise; reproducible; `check_env` passes. Verified by `tests/test_environment.py`.
- [x] **T7 Documentation.** README, docs/phase1_design.md, TODO.md written.
- [x] **T8 Validation.** AC: `pytest -q` (53 passed), `ruff check .` (passed), `ruff format --check .` (18 files formatted), and `examples/random_rollout.py` all pass.

## Phase 2 — PyTorch DQN Agent

- [x] **T9 PyTorch dependency.** Added `torch>=2.2,<3` (`2.15.0+cpu` installed and verified).
- [x] **T10 Q-network & Replay buffer.** `QNetwork` MLP and `ReplayBuffer` storing `terminated` (not `done`).
- [x] **T11 DQN agent & Checkpointing.** `DQNAgent`, target network sync, linear epsilon-greedy, Bellman targets, `save_checkpoint` / `load_checkpoint`, and `train_dqn`.
- [x] **T12 Phase 2 unit tests & docs.** `tests/test_replay_buffer.py`, `tests/test_q_network.py`, `tests/test_dqn.py`, and `docs/phase2_design.md`.

## Phase 3 — Training Pipeline and Experimentation

- [x] **T13 YAML configuration.** Added `pyyaml>=6.0,<7`, `configs/default.yaml`, and `load_experiment_config` with strict key/value validation.
- [x] **T14 Training pipeline & diagnostics.** Implemented `run_training`, `evaluate_policy`, `config_snapshot.json`, `metrics.jsonl`, `summary.json`, and `best.pt`/`latest.pt` checkpointing.
- [x] **T15 CLI & tests.** Implemented `python -m app.training` CLI and `tests/test_training.py`.

## Phase 4 — Evaluation and Baseline Comparison

- [x] **T16 Baselines.** Implemented `RandomPolicy`, `FixedDifficultyPolicy`, and observable-only `RuleBasedAdaptivePolicy`.
- [x] **T17 Multi-seed evaluation & held-out profiles.** Implemented `evaluate_policy_across_seeds`, `HELD_OUT_PROFILES`, `action_entropy`, and `format_comparison_table` (reporting mean ± std across seeds).
- [x] **T18 CLI, reward ablation & tests.** Implemented `python -m app.evaluation` (with `--ablate-challenge`) and `tests/test_evaluation.py`.

## Phase 5 — MLflow and Model Registry

- [x] **T19 MLflow dependency & tracker.** Added `mlflow>=2.14,<4` (`3.18.0` installed), `MLflowConfig`, `flatten_config`, and `log_training_run` (params, metrics, artifacts, PyTorch model).
- [x] **T20 Model Registry & CLI.** Implemented `load_registered_q_network`, `python -m app.tracking`, and `tests/test_tracking.py`.

## Phase 6 — FastAPI Backend

- [x] **T21 Schemas & ModelService.** Implemented Pydantic v2 validation (`[0, 1]`, finite checks) and `ModelService` (checkpoint & MLflow loading).
- [x] **T22 FastAPI endpoints & tests.** Implemented `/health`, `/model-info`, `/recommend`, and `tests/test_api.py`.

## Phase 7 — Docker, CI/CD and Monitoring

- [x] **T23 Operational monitoring.** Implemented `InferenceMonitor`, structured JSON logs, `/metrics`, and `/metrics/prometheus`.
- [x] **T24 Docker & CI/CD.** Added `Dockerfile`, `.dockerignore`, `.github/workflows/ci.yml`, and `tests/test_monitoring.py`.

## Phase 8 — Documentation and Portfolio Demonstration

- [x] **T25 Benchmark & evaluation report.** Ran 300-episode training + 5-seed evaluation + ablation; documented results in `docs/evaluation_report.md`.
- [x] **T26 Demo, interview guide & portfolio polish.** Added `examples/compare_session.py`, `docs/interview_guide.md`, and polished `README.md`.

## Decisions log

- uv as dependency manager; Python 3.12 pinned, `requires-python >=3.11`.
- Dataclass configs now; YAML deferred to Phase 3 (avoids an unneeded PyYAML dependency).
- Mastery estimate in the observation is an Elo-style estimator from observable answers only.
- Termination = simulated disengagement only; time limit = truncation.
- Reward: 5 logged components; challenge term overlaps with learning gain by design.

## Open issues

- Challenge and learning-gain terms use hidden simulator truth (simulation-only).
- Parameters uncalibrated; sanity checks only.
- Partial observability may limit a feed-forward agent.
- On Windows machines with Smart App Control, create `.venv` with `python -m venv .venv` (signed python.org installer) rather than `uv venv` (whose unsigned shim is blocked).
