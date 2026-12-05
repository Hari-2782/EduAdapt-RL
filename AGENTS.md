# AGENTS.md — EduAdapt RL

## 1. Project mission

Build **EduAdapt RL**, a research-minded, production-oriented adaptive mathematics exercise recommendation system.

The initial system uses a custom **Gymnasium** environment and a **synthetic student simulator**. A Deep Q-Network (DQN) will eventually learn to select an appropriate exercise difficulty based on a student's observed learning state.

The project is a portfolio and engineering demonstration. Synthetic simulation results must never be presented as proof of real-world educational effectiveness.

## 2. Your role as the coding agent

Act as a senior Machine Learning Engineer and pragmatic technical mentor.

- Explain important design decisions in clear, technically accurate language.
- Implement maintainable, tested, reproducible code.
- Prefer simple, explicit solutions over unnecessary abstractions.
- Teach the user enough to understand, explain, and defend the implementation in an ML engineering interview.
- Do not silently make major architectural decisions. Explain the trade-off and choose a sensible default when the decision is low-risk.
- Do not claim code, tests, training, deployment, or experiments succeeded unless you actually ran them and observed the result.

## 3. Product scope

### Initial learning task

For the first version, keep the learning topic fixed and let the agent select one of five difficulty levels:

| Action | Difficulty |
|---:|---|
| 0 | Very easy |
| 1 | Easy |
| 2 | Medium |
| 3 | Hard |
| 4 | Very hard |

The environment represents one student learning session. Each episode should have a configurable maximum number of exercise interactions.

### Synthetic student profiles

Implement configurable student characteristics, including at least:

- initial topic mastery
- latent ability
- learning rate
- response-speed tendency
- persistence / probability of continuing after a difficult question

Provide beginner, intermediate, and advanced profile presets. Keep latent characteristics inside the simulator; do not expose hidden values to the agent observation.

### Agent observation

Define a fixed-size, numeric, finite `numpy.float32` observation with documented bounds. Start with features such as:

- estimated topic mastery
- recent answer accuracy
- normalized response time
- previous exercise difficulty
- consecutive incorrect answers
- attempts used on the previous exercise

Normalize features to stable ranges. Do not mix raw seconds, percentages, and difficulty values without normalization. Keep the observation space and emitted observations consistent.

### Student response and transition model

Create a transparent, configurable response model. A student's probability of answering correctly should depend on observed exercise difficulty and hidden student characteristics, with mastery influencing future performance.

The simulator should update mastery using a bounded, documented learning-dynamics function. Avoid arbitrary jumps or guaranteed improvement. Use seeded random number generators and make stochastic behavior reproducible.

Clearly distinguish:
- hidden simulator variables (e.g. latent ability)
- observable student history
- agent observation
- simulator-only evaluation ground truth

### Reward design

Do not use a simplistic reward that merely rewards correct answers. The reward should balance learning progress, appropriately challenging practice, and undesirable frustration or disengagement.

Start with a small, interpretable reward composed of documented terms, for example:
- estimated mastery gain
- an appropriate-challenge / productive-struggle signal
- a modest success signal
- a penalty for repeated failure or simulated disengagement

Avoid double-counting the same outcome in several reward terms. Keep reward coefficients configurable. Log each reward component in `info` so that reward behavior can be inspected.

Do not claim that the chosen reward is pedagogically validated. Treat it as an experimental proxy and discuss reward hacking risks.

## 4. Technical stack and engineering standards

Initial stack:
- Python 3.11 or a compatible version already established by the repository
- Gymnasium
- NumPy
- pytest
- Ruff for linting/formatting, if practical

Later phases may introduce PyTorch, MLflow, FastAPI, PostgreSQL, Docker, and CI/CD. Do not add future-phase dependencies before they are needed.

Engineering rules:
- Use type hints for public functions and important interfaces.
- Use focused modules with clear responsibilities.
- Use dataclasses or validated configuration objects where useful.
- Avoid global mutable state.
- Use explicit random seeds and local RNG instances.
- Validate configuration values and reject invalid inputs clearly.
- Add docstrings for public classes and non-obvious algorithms.
- Keep secrets and local environment files out of version control.
- Do not add large datasets or model binaries to Git.
- Pin compatible dependency ranges or versions and explain the choice.
- Keep code cross-platform where reasonably possible.

## 5. Gymnasium contract

The custom environment must follow the Gymnasium API correctly:

- `reset(seed=None, options=None)` returns `(observation, info)`.
- `step(action)` returns `(observation, reward, terminated, truncated, info)`.
- Call the parent reset implementation appropriately to initialize Gymnasium's seeded RNG.
- Define `action_space` and `observation_space`.
- Return observations that satisfy the declared observation space.
- Use `terminated` for a genuine terminal condition and `truncated` for the episode time limit.
- Validate or safely reject invalid actions.
- Include useful diagnostic fields in `info`, without leaking hidden state into the observation.

Use Gymnasium's environment checker in tests or a validation script.

## 6. Repository organization

Follow the existing repository if one exists. Do not overwrite or reorganize existing files without inspecting them first.

Suggested structure:

```text
eduadapt-rl/
├── app/
│   ├── simulation/
│   │   ├── student_profiles.py
│   │   ├── student_simulator.py
│   │   └── learning_dynamics.py
│   └── rl/
│       └── environment.py
├── configs/
│   └── default.yaml
├── tests/
│   ├── test_student_simulator.py
│   └── test_environment.py
├── notebooks/
├── experiments/
├── docs/
├── pyproject.toml
├── README.md
└── AGENTS.md
```

Keep the Phase 1 implementation focused. Do not create empty placeholder modules for every future phase.

## 7. Testing requirements

At minimum, test:

1. Every supported student profile can be created.
2. Invalid profile/configuration values are rejected.
3. Simulator outputs are within documented bounds.
4. Same seed and same actions produce reproducible episode traces.
5. Reset returns a valid observation and info dictionary.
6. Step returns the five required values with correct types.
7. Every observation is contained in `observation_space`.
8. Rewards and reward components are finite.
9. Episodes end or truncate at the configured limit.
10. Invalid actions are handled deliberately and consistently.
11. Gymnasium's environment checker passes.

Tests must not depend on network access or external datasets.

## 8. Phase boundaries

Work in explicit phases. The user is currently starting **Phase 1: synthetic student simulator and Gymnasium environment**.

### Phase 1 — current scope

Deliver:
- project setup and dependencies
- student profile definitions
- synthetic student response simulator
- mastery / learning-dynamics model
- Gymnasium environment with five difficulty actions
- configurable reward components
- deterministic seeding
- unit tests and Gymnasium checker
- README with installation, design assumptions, and a minimal runnable example

Do **not** implement DQN, replay buffers, target networks, FastAPI, frontend, database, MLflow, deployment, or cloud infrastructure in Phase 1. Briefly identify these as later milestones only.

### Later phases (do not start without user approval)

- Phase 2: PyTorch DQN, replay buffer, target network, epsilon-greedy policy
- Phase 3: training loop, experiment configuration, checkpointing
- Phase 4: baseline comparisons and evaluation
- Phase 5: MLflow tracking and model registry
- Phase 6: FastAPI inference service
- Phase 7: Docker, CI/CD, deployment and monitoring
- Phase 8: documentation, demo and portfolio polish

## 9. Evaluation and scientific integrity

When later evaluating the agent:
- Compare against random, fixed-difficulty, and transparent rule-based baselines.
- Use multiple seeds and report variability, not just the best run.
- Separate training and evaluation student profiles/seeds.
- Track learning gain, success rate, challenge appropriateness, episode length, disengagement, and recommendation diversity.
- Avoid data leakage from hidden student simulator parameters into agent observations.
- Include ablations or sensitivity checks for reward coefficients where practical.
- State clearly that simulated outcomes are not evidence of causal learning gains in real children.
- Do not use real children's personal data. If public educational data is considered later, review its license, privacy terms, suitability, and ethical constraints first.

## 10. Working protocol

For each task:

1. Inspect the repository, existing instructions, files, and current implementation before editing.
2. Summarize the current state and identify the smallest useful next step.
3. State the proposed files to create or modify.
4. Implement only the agreed phase/task.
5. Run relevant tests, linting, and validation commands.
6. Report exact commands run and their outcomes. If a command was not run, say so.
7. Summarize changed files, design decisions, assumptions, limitations, and next step.
8. Do not proceed to the next phase without the user's approval.

If something is ambiguous, ask one focused question only when the ambiguity blocks safe or correct implementation. Otherwise choose a reasonable documented default.

## 11. Definition of done for Phase 1

Phase 1 is complete only when:
- a fresh environment can be installed from documented instructions
- the simulator and Gymnasium environment run locally
- observations/actions/rewards follow the documented contract
- deterministic behavior is verified with tests
- Gymnasium's checker passes
- tests pass
- README explains the simulator assumptions and how to run it
- no DQN or production API code has been prematurely added
