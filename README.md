# EduAdapt RL

An adaptive mathematics exercise recommendation project. **Phase 1** provides a synthetic student
simulator and a Gymnasium environment in which an agent picks the difficulty (5 levels) of the next
exercise. **Phase 2** adds a PyTorch DQN agent, replay buffer, target network, and checkpointing.
**Phase 3** adds a reproducible YAML-configured training pipeline, diagnostics, and checkpoint
management. **Phase 4** adds baseline policies, multi-seed evaluation with variability (`mean ± std`),
held-out synthetic student profiles, and reward ablation. **Phase 5** adds local MLflow
experiment tracking and Model Registry support. **Phase 6** adds a FastAPI inference service
(`/health`, `/model-info`, `/recommend`). **Phase 7** adds Docker packaging, GitHub Actions CI,
and operational monitoring (`/metrics`, `/metrics/prometheus`). Portfolio polish (Phase 8) is next.

> **All data is synthetic.** Results from this simulator are not evidence of real-world
> educational effectiveness. The learning dynamics and reward are experimental proxies and have
> not been validated by educational science. No real children's data is used.

## Architecture

```text
app/
├── simulation/
│   ├── student_profiles.py   # hidden traits, ranges, beginner/intermediate/advanced presets
│   ├── learning_dynamics.py  # bounded mastery update (pure functions)
│   └── student_simulator.py  # response model, attempts, response time, disengagement
└── rl/
    ├── reward.py             # configurable reward components
    └── environment.py        # EduAdaptEnv (Gymnasium) + observation encoding
└── agent/
    ├── q_network.py          # PyTorch MLP Q-network
    ├── replay_buffer.py      # fixed-capacity NumPy experience replay
    └── dqn.py                # DQNAgent, Bellman targets, epsilon-greedy, checkpoints
└── training/
    ├── config.py             # YAML ExperimentConfig loader & validation
    ├── pipeline.py           # training loop, periodic eval, metrics & checkpoints
    └── __main__.py           # CLI: python -m app.training
└── evaluation/
    ├── baselines.py          # Random, FixedDifficulty, RuleBasedAdaptive policies
    ├── evaluator.py          # multi-seed eval, held-out profiles, action entropy
    └── __main__.py           # CLI: python -m app.evaluation
└── tracking/
    ├── mlflow_tracker.py     # MLflow experiment tracking & model registry
    └── __main__.py           # CLI: python -m app.tracking
└── api/
    ├── schemas.py            # Pydantic request/response validation
    ├── service.py            # checkpoint & MLflow model inference
    └── main.py               # FastAPI app (/health, /model-info, /recommend)
configs/default.yaml          # default hyperparameters
examples/random_rollout.py    # minimal runnable example
tests/                        # pytest suite incl. Gymnasium check_env and DQN tests
docs/                         # phase1_design.md, phase2_design.md
```

Simulator logic is kept separate from the Gymnasium layer. Configuration lives in validated frozen
dataclasses (`SimulatorConfig`, `LearningDynamicsConfig`, `RewardConfig`, `EnvConfig`).
YAML configs are deferred to Phase 3.

## Installation

```bash
uv sync                     # recommended (Python 3.12 pinned in .python-version)
# or, without uv:
pip install -e . pytest ruff
```

Dependencies (Phase 1 only):

| Package | Range | Why |
|---|---|---|
| gymnasium | `>=1.0,<2` | 5-tuple `step` API and `check_env`; avoids a future major break |
| numpy | `>=1.26,<3` | `Generator` RNG, float32 observations |
| pytest, ruff (dev) | `>=8`, `>=0.6` | tests and lint/format |

## Run

```bash
uv run python examples/random_rollout.py --seed 0 --profile beginner
```

```python
from app.rl import EduAdaptEnv

env = EduAdaptEnv()
obs, info = env.reset(seed=0, options={"profile": "intermediate"})
obs, reward, terminated, truncated, info = env.step(2)  # recommend "Medium"
print(info["reward_components"])
```

## Tests and lint

```bash
uv run pytest -q
uv run ruff check .
uv run ruff format --check .
```

## Design summary (details in [docs/phase1_design.md](docs/phase1_design.md))

**Actions** `Discrete(5)`: 0 very easy, 1 easy, 2 medium, 3 hard, 4 very hard.

**Observation** `Box(0, 1, (6,), float32)`: estimated mastery (Elo-style, from observable answers
only), recent accuracy, normalized response time, previous difficulty, consecutive incorrect
(capped), previous attempts. Hidden traits and true mastery are **not** exposed, so the task is
partially observable (a POMDP). Simulator-only ground truth is in `info["eval"]` and must never be
given to an agent.

**Student model**: logistic probability of a correct attempt from mastery, hidden ability and
difficulty; up to 3 attempts with persistence-based retries; log-normal response times; mastery
update that peaks for slightly-harder-than-current exercises and is bounded in [0, 1].

**Termination vs truncation**: `terminated` = simulated disengagement (frustration or boredom
hazard); `truncated` = `max_steps` (default 30) time limit.

**Reward** (each term in `info["reward_components"]`): learning gain, appropriate-challenge bonus,
small success bonus, repeated-failure penalty, disengagement penalty. Weights are configurable.
It is an experimental proxy with known hacking risks (see design doc).

**Seeding**: `env.reset(seed=...)` seeds Gymnasium's `np_random`, which feeds trait sampling and
the simulator. No global random state is used. Same seed and actions give identical traces.

## Known limitations

- Parameters are uncalibrated, hand-chosen defaults.
- The challenge and learning-gain reward terms use simulator ground truth, unavailable in production.
- Observation is partial; a plain feed-forward agent may be limited.
- On Windows machines with Application Control, the `.venv` interpreter may need allow-listing.

## Roadmap (not started)

Phase 2 DQN · 3 training pipeline · 4 baselines and evaluation · 5 MLflow · 6 FastAPI ·
7 Docker/CI/CD · 8 documentation and demo. See [TODO.md](TODO.md).
