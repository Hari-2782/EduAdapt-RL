# EduAdapt RL

An end-to-end, research-minded Reinforcement Learning project for adaptive mathematics exercise
recommendation. A PyTorch **Deep Q-Network (DQN)** learns to select exercise difficulty across 5
levels in a custom **Gymnasium** environment backed by a **synthetic student simulator**, with
multi-seed baseline evaluation, **MLflow** experiment tracking & model registry, **FastAPI**
inference serving, **Docker**, **GitHub Actions CI**, and operational monitoring.

> **All data is synthetic.** Results from this simulator are experimental proxies and are **not**
> evidence of real-world educational effectiveness. No real children's data is used.

## Architecture

```text
app/
├── simulation/                 # Phase 1: Synthetic student simulator (hidden traits + dynamics)
│   ├── student_profiles.py     #   beginner, intermediate, advanced presets & validation
│   ├── learning_dynamics.py    #   bounded [0, 1] ZPD mastery update
│   └── student_simulator.py    #   IRT-style response, retries, response time, disengagement
├── rl/                         # Phase 1: Gymnasium POMDP environment
│   ├── reward.py               #   5-term interpretable reward + breakdown logging
│   └── environment.py          #   EduAdaptEnv (Discrete(5), Box(0,1,(6,),float32))
├── agent/                      # Phase 2: PyTorch DQN agent
│   ├── q_network.py            #   MLP Q-network (6 -> 64 -> 64 -> 5)
│   ├── replay_buffer.py        #   NumPy ring buffer storing terminated (not truncated)
│   └── dqn.py                  #   DQNAgent, target sync, Bellman targets, checkpoints
├── training/                   # Phase 3: YAML config & reproducible training CLI
│   ├── config.py               #   ExperimentConfig YAML loader & strict validation
│   ├── pipeline.py             #   periodic eval, metrics.jsonl, best.pt / latest.pt
│   └── __main__.py             #   python -m app.training
├── evaluation/                 # Phase 4: Baselines, multi-seed eval & reward ablation
│   ├── baselines.py            #   Random, FixedDifficulty, RuleBasedAdaptive
│   ├── evaluator.py            #   mean ± std across seeds, held-out profiles, entropy
│   └── __main__.py             #   python -m app.evaluation
├── tracking/                   # Phase 5: MLflow tracking & Model Registry
│   ├── mlflow_tracker.py       #   params, metrics, artifacts, eduadapt-dqn registry
│   └── __main__.py             #   python -m app.tracking
└── api/                        # Phases 6–7: FastAPI inference & monitoring
    ├── schemas.py              #   Pydantic v2 validation ([0, 1], finite)
    ├── service.py              #   checkpoint & MLflow model loading
    ├── monitoring.py           #   structured JSON logs, /metrics, /metrics/prometheus
    └── main.py                 #   /health, /model-info, /recommend
```

## Installation

```bash
# Python >= 3.11 (3.12 pinned in .python-version)
py -3.12 -m venv .venv
uv pip install --python .\.venv\Scripts\python.exe -e . httpx2 pytest ruff
# or with pip:
pip install -e . httpx2 pytest ruff
```

*(Note: on Windows with Smart App Control, create `.venv` with `py -3.12 -m venv .venv` using a
signed Python.org installer rather than `uv venv`'s unsigned shim.)*

## Quickstart

```bash
# 1. Run a single random rollout
.\.venv\Scripts\python.exe examples/random_rollout.py --seed 0 --profile beginner

# 2. Train DQN (300 episodes)
.\.venv\Scripts\python.exe -m app.training --config configs/default.yaml --output-dir experiments/phase8_dqn

# 3. Evaluate DQN vs baselines (5 seeds, standard + held-out + reward ablation)
.\.venv\Scripts\python.exe -m app.evaluation --checkpoint experiments/phase8_dqn/checkpoints/best.pt --ablate-challenge

# 4. Side-by-side session comparison
.\.venv\Scripts\python.exe examples/compare_session.py --seed 42 --profile beginner --checkpoint experiments/phase8_dqn/checkpoints/best.pt

# 5. Train, log to MLflow, and register model
.\.venv\Scripts\python.exe -m app.tracking --episodes 50 --seed 0

# 6. Serve FastAPI inference API (or via Docker)
$env:EDUADAPT_CHECKPOINT="experiments/phase8_dqn/checkpoints/best.pt"
.\.venv\Scripts\python.exe -m uvicorn app.api.main:app --host 127.0.0.1 --port 8000
```

```bash
docker build -t eduadapt-rl .
docker run -p 8000:8000 -e EDUADAPT_CHECKPOINT=/app/best.pt eduadapt-rl
```

## Tests & Lint

```bash
.\.venv\Scripts\python.exe -m ruff check .
.\.venv\Scripts\python.exe -m ruff format --check .
.\.venv\Scripts\python.exe -m pytest -q
```

## Documentation

- [Phase 1 Design & Math](docs/phase1_design.md) — response model, learning dynamics, POMDP framing, reward-hacking analysis
- [Phase 2 Design](docs/phase2_design.md) — DQN architecture, `terminated` vs `truncated`, stability choices
- [Evaluation Report](docs/evaluation_report.md) — 300-episode DQN vs baselines, held-out profiles, and `w_challenge=0.0` ablation
- [Interview Guide](docs/interview_guide.md) — technical talking points and trade-offs
- [Project Roadmap & Decisions](TODO.md)
