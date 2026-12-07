# EduAdapt RL

**EduAdapt RL** is an adaptive mathematics tutoring and Reinforcement Learning difficulty-recommendation system built with **PyTorch**, **Gymnasium**, **Bayesian Knowledge Tracing (BKT)**, **MLflow**, and **FastAPI**.

It combines:
- An **interactive adaptive math tutor** (web UI + REST API + SQLite session storage) with 4 topics (`arithmetic`, `fractions`, `algebra`, `percentages`), 5 difficulty levels, deterministic hints, step-by-step worked solutions, misconception diagnosis, prerequisite routing, spaced repetition, and pre/post/delayed-retention assessments.
- A **Reinforcement Learning research & MLOps pipeline** featuring custom Gymnasium environments (`EduAdaptEnv` and `TutorEnv`), DQN / Double DQN agents, multi-seed baseline comparisons, reward ablations, MLflow tracking & model registry, Prometheus-compatible operational metrics, Docker, and GitHub Actions CI.

> **Disclaimer:** RL policies are trained and evaluated on a **synthetic student simulator**. Simulated learning gains and metrics are experimental proxies and are **not** evidence of real-world educational effectiveness. No real children's personal data is collected or used.

---

## Key Features

- **Knowledge Tracing & Curriculum (`app/knowledge/`):**
  - Per-topic **BKT** mastery tracking (`arithmetic`, `fractions`, `algebra`, `percentages`).
  - Topic prerequisite graph (`arithmetic` → `fractions` → `percentages`, `arithmetic` → `algebra`) and exponential forgetting-curve spaced-repetition scheduling.
- **Interactive Math Tutor (`app/tutor/`, `app/assessment/`):**
  - Procedural problem generator across 4 topics × 5 difficulty levels with exact integer answers, hints, worked solutions, and misconception feedback.
  - Pre-test, post-test, and delayed-retention assessment engine persisted to local SQLite (`data/client_sessions.db`).
- **RL Environments & Agents (`app/simulation/`, `app/rl/`, `app/agent/`):**
  - `EduAdaptEnv`: POMDP environment (`Discrete(5)` difficulties, `Box(0, 1, (6,), float32)` observable features, 5-term interpretable reward, disengagement termination vs. time-limit truncation).
  - `TutorEnv`: Pedagogical environment (`Discrete(6)` actions including hints, worked examples, and prerequisite review; `Box(0, 1, (8,), float32)` BKT/retention/help-rate state).
  - `DQNAgent`: PyTorch MLP Q-network, experience replay storing `terminated` (preserving truncation bootstrapping), target network sync, Double DQN support, and reproducible seeding.
- **Training, Evaluation & MLOps (`app/training/`, `app/evaluation/`, `app/tracking/`, `app/api/`):**
  - YAML-configured training CLI (`configs/default.yaml`), multi-seed evaluator with held-out synthetic profiles and reward ablations (`Random`, `FixedDifficulty`, `RuleBasedAdaptive`, `BKTAdaptive`, `DQN`).
  - MLflow parameter/metric/artifact logging and model registry (`eduadapt-dqn`).
  - FastAPI service (`/` web UI, `/docs`, `/health`, `/model-info`, `/recommend`, `/tutor/*`, `/assessment/*`, `/metrics`, `/metrics/prometheus`), structured JSON logs, and `Dockerfile` + GitHub Actions CI.

---

## Project Structure

```text
app/
├── simulation/        # Synthetic student profiles, IRT-style response, bounded ZPD dynamics
├── knowledge/         # BKT topic mastery, prerequisite graph, spaced repetition
├── rl/                # EduAdaptEnv, TutorEnv, and configurable multi-term reward
├── agent/             # PyTorch QNetwork, ReplayBuffer, DQNAgent (DQN / Double DQN)
├── training/          # YAML ExperimentConfig loader, training pipeline, checkpoints
├── evaluation/        # Baselines, multi-seed evaluation, held-out profiles, ablations
├── tracking/          # MLflow experiment tracking and Model Registry integration
├── tutor/             # 4-topic exercise generator, misconception diagnosis, SQLite sessions
├── assessment/        # Pre-test, post-test, and delayed-retention assessments
└── api/               # FastAPI inference & tutor endpoints, monitoring, static web UI
configs/               # Default YAML hyperparameters
docs/                  # Mathematical design, evaluation report, interview guide
examples/              # CLI rollout and policy comparison scripts
tests/                 # Pytest unit & integration test suite
```

---

## Installation

Requires Python `>=3.11` (`3.12` pinned in `.python-version`).

```powershell
py -3.12 -m venv .venv
uv pip install --python .\.venv\Scripts\python.exe -e . httpx2 pytest ruff
# or with pip:
pip install -e . httpx2 pytest ruff
```

---

## Quickstart

### 1. Run the Web App & API (Auto-Reload)
```powershell
$env:EDUADAPT_CHECKPOINT="experiments/phase8_dqn/checkpoints/best.pt"
.\.venv\Scripts\python.exe -m app.api
```
Open `http://127.0.0.1:8000` for the **Student Tutor**, **Pre/Post/Retention Assessments**, and **RL & MLOps Inspector**, or `http://127.0.0.1:8000/docs` for Swagger UI.

### 2. Train & Evaluate the DQN Agent
```powershell
# Train for 300 episodes
.\.venv\Scripts\python.exe -m app.training --config configs/default.yaml --output-dir experiments/phase8_dqn

# Compare against baselines across 5 seeds (standard, held-out, and w_challenge=0 ablation)
.\.venv\Scripts\python.exe -m app.evaluation --checkpoint experiments/phase8_dqn/checkpoints/best.pt --ablate-challenge

# Train and log run + model to local MLflow
.\.venv\Scripts\python.exe -m app.tracking --episodes 50 --seed 0
```

### 3. Run in Docker
```bash
docker compose up -d --build
# or standalone:
docker build -t eduadapt-rl:latest .
docker run -p 8000:8000 eduadapt-rl:latest
```

---

## Benchmark Snapshot (Synthetic Simulator)

Evaluated over **5 seeds × 30 episodes/seed** (full report in [docs/evaluation_report.md](docs/evaluation_report.md)):

| Policy | Return | Mastery Gain | In-Band Challenge | Disengagement |
|---|---:|---:|---:|---:|
| `random` | `+3.75±0.72` | `+0.154±0.012` | `22.0±2.6%` | `53.3±5.6%` |
| `fixed_very_easy` | `+1.98±0.83` | `+0.054±0.017` | `42.0±8.8%` | `75.3±5.4%` |
| `rule_based` | `+10.04±0.86` | `+0.315±0.031` | `56.9±3.8%` | `27.3±8.0%` |
| **`dqn` (300 ep)** | **`+11.48±0.79`** | **`+0.329±0.024`** | **`64.5±2.4%`** | **`16.7±9.7%`** |

---

## Tests & Lint

```powershell
.\.venv\Scripts\python.exe -m ruff check .
.\.venv\Scripts\python.exe -m ruff format --check .
.\.venv\Scripts\python.exe -m pytest -q
```

## Further Documentation
- [Simulator & Environment Design](docs/phase1_design.md)
- [DQN Architecture Notes](docs/phase2_design.md)
- [Evaluation & Ablation Report](docs/evaluation_report.md)
- [ML Engineer Interview Guide](docs/interview_guide.md)
