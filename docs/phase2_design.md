# Phase 2 design: PyTorch DQN agent

Phase 2 adds a Deep Q-Network (DQN) agent in `app/agent/` to learn difficulty selection on `EduAdaptEnv`.

## Components

- `QNetwork` ([app/agent/q_network.py](file:///d:/Workspace/Projects/AI-ML/EduAdapt-RL/app/agent/q_network.py)):
  MLP mapping the 6-dimensional observation to 5 discrete Q-values (`6 -> 64 -> 64 -> 5`, ReLU activations).
- `ReplayBuffer` ([app/agent/replay_buffer.py](file:///d:/Workspace/Projects/AI-ML/EduAdapt-RL/app/agent/replay_buffer.py)):
  Fixed-capacity ring buffer storing `(obs, action, reward, next_obs, terminated)`.
  Crucially, it stores `terminated` (genuine disengagement) rather than `terminated or truncated`,
  so episodes that end at `max_steps` still bootstrap future value in the Bellman target.
- `DQNAgent` & `train_dqn` ([app/agent/dqn.py](file:///d:/Workspace/Projects/AI-ML/EduAdapt-RL/app/agent/dqn.py)):
  - **Target network:** frozen copy of `q_net` synced every `target_update_interval` gradient steps (default `200`).
  - **Bellman target:** `r + gamma * (1 - terminated) * max_a' Q_target(s', a')` with Smooth L1 (Huber) loss and Adam (`lr=1e-3`).
  - **Exploration:** linear epsilon-greedy decay from `1.0` to `0.05` over `2000` environment steps using a local `np.random.Generator`.
  - **Checkpointing:** `save_checkpoint` / `load_checkpoint` persist `DQNConfig`, `q_net`, `target_net`, `optimizer`, `env_steps`, `grad_steps`, and RNG state.

## Interview & Engineering Notes

- **Why a target network?** Without a slowly updated target, the regression target `r + gamma * max Q(s', a')` shifts on every gradient step, which can destabilize Q-learning.
- **Why `terminated` vs `done`?** In Gymnasium, `truncated=True` means the session hit `max_steps=30`, not that the student's future value is zero. Masking with `1 - terminated` preserves bootstrapping on time limits.
- **Partial observability caveat:** The 6-feature observation is a POMDP summary, so a stateless MLP DQN may still leave performance on the table compared to frame-stacked or recurrent architectures (future ablation).
