# ML Engineer Interview Guide — EduAdapt RL

## 1. Problem Framing & POMDP
- **Why is this a POMDP rather than a fully observable MDP?**
  The student's true mastery `m` and latent traits (`ability`, `learning_rate`, `speed`, `persistence`, `frustration_tolerance`) are hidden inside `StudentSimulator` and never placed in the 6-feature observation. The agent only sees noisy observable summaries (`estimated_mastery` from an Elo-style filter, `recent_accuracy`, `normalized_response_time`, `previous_difficulty`, `consecutive_incorrect`, `previous_attempts`).
- **Why keep hidden traits out of the observation?**
  In production, a recommender cannot read a student's latent ability or true mastery directly. Exposing them would leak simulator ground truth and produce unrealistically optimistic policies.

## 2. Gymnasium Contract: `terminated` vs `truncated`
- `terminated=True` means simulated disengagement (frustration or boredom). There is no future reward, so the Bellman target does **not** bootstrap: `y = r`.
- `truncated=True` means the session hit `max_steps=30`. The student could still learn further, so `ReplayBuffer` stores `terminated` (not `terminated or truncated`), preserving bootstrapping: `y = r + gamma * max_a' Q_target(s', a')`.

## 3. DQN Architecture & Stability Choices
- **Target network:** Frozen copy of `q_net` synced every 200 gradient steps so TD targets stay stationary during updates.
- **Smooth L1 (Huber) loss & gradient clipping:** Prevents large TD errors (e.g., `-2.0` disengagement spikes) from destabilizing Q-value regression.
- **Deterministic seeding:** `EduAdaptEnv` passes Gymnasium's `np_random` to trait sampling and simulation; `DQNAgent` uses `torch.random.fork_rng` and a local `np.random.Generator` so runs reproduce bit-for-bit without mutating global RNG.

## 4. Reward Design & Reward Hacking
- **Why not reward accuracy alone?**
  A policy maximizing correctness picks `Very easy` (`0`) every step—yielding ~88–95% accuracy but near-zero mastery gain and high boredom disengagement.
- **Known reward-hacking risks & limitations:**
  1. `learning_gain` and `challenge` read simulator ground truth (unavailable in real classrooms).
  2. `challenge` and `learning_gain` overlap; Phase 4 includes a `w_challenge=0.0` ablation to verify policy ranking doesn't collapse without it.
  3. All simulator parameters are hand-chosen experimental proxies, never validated educational science.

## 5. Production & MLOps Architecture
- **Experiment tracking & registry:** MLflow logs flattened hyperparameters, per-episode train/eval curves, checkpoints, and registers versioned PyTorch models (`eduadapt-dqn`).
- **Serving & monitoring:** FastAPI (`/health`, `/model-info`, `/recommend`) validates the 6 normalized features in `[0, 1]` via Pydantic v2, emits structured JSON logs, and exposes `/metrics` and `/metrics/prometheus` for latency, action distribution, and running feature means.
- **CI/CD & Packaging:** `Dockerfile` (`python:3.12-slim`) + GitHub Actions running `ruff check`, `ruff format --check`, and `pytest`.
