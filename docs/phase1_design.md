# Phase 1 design: synthetic student simulator and environment

All data is synthetic. Assumptions below are experimental, not validated educational science.

## Variable taxonomy

| Category | Variables | Visible to agent? |
|---|---|---|
| Hidden simulator variables | initial_mastery, ability, learning_rate, speed, persistence, frustration_tolerance, **true mastery** | No |
| Observable history | correctness, attempts used, response time, chosen difficulty, failure streak | Yes (via features) |
| Agent observation | the 6 features below | Yes |
| Simulator-only evaluation truth | `info["eval"]`: true_mastery, mastery_gain, p_correct | No |

## Response model

Difficulty levels `b = (0.1, 0.3, 0.5, 0.7, 0.9)` sit on the mastery scale. Per attempt:

p = g + (1 − g) · σ(k · (m + θ − b[a]))

g = guess floor (0.05), k = slope (10), m = true mastery, θ = ability, σ = logistic.
Up to K = 3 attempts. After a wrong attempt (k < K) the student retries with probability
`persistence`, else gives up. Each attempt's time is `base_time[a] · speed · exp(N(0, 0.25²))`;
response time is the sum over attempts.

## Learning dynamics

gap c = b − m. zpd(c) = exp(−(c − c*)² / (2w²)), with c* = 0.1, w = 0.12.

Δm = λ · (1 − m) · zpd(c) · φ − δ · m · 𝟙[consecutive_incorrect > τ]

φ = 1 if correct; 0.3 if wrong but persisted (productive struggle); 0 if gave up. δ = 0.02.
m′ = clip(m + Δm, 0, 1). The (1 − m) factor makes gains shrink near 1. Mastery can fall.

**Worked example.** m = 0.4, λ = 0.1, Medium (b = 0.5): c = 0.1, zpd = 1, correct →
Δm = 0.1 · 0.6 · 1 · 1 = 0.06. Very easy (b = 0.1): c = −0.3, zpd = exp(−0.16/0.0288) ≈ 0.004,
so Δm ≈ 0.0002 (essentially nothing). The unit test `test_worked_example` covers the first case.

## Disengagement (the genuine terminal condition)

h = clip(h₀ + α · (1 − ρ) · max(0, streak_fail − τ) + β · max(0, easy_streak − τ_b), 0, 1)

h₀ = 0.005, α = 0.08, β = 0.05, τ_b = 3. An easy success is a correct answer with p ≥ 0.9.
Quitting sets `terminated=True`; reaching `max_steps` sets `truncated=True`.

## Observation (`Box(0, 1, (6,), float32)`)

| # | Feature | Normalization | Kind | Reset value |
|---|---|---|---|---|
| 0 | estimated_mastery | Elo estimate in [0, 1] | Estimated | 0.5 |
| 1 | recent_accuracy | mean of last 5 outcomes | Observable | 0.5 |
| 2 | normalized_response_time | min(t / 300 s, 1) | Observable | 0 |
| 3 | previous_difficulty | action / 4 | Observable | 0.5 |
| 4 | consecutive_incorrect | min(n, 5) / 5 | Observable | 0 |
| 5 | previous_attempts | (attempts − 1) / (K − 1) | Observable | 0 |

**Elo estimator** (uses population parameters, no hidden values):
p̂ = g + (1 − g) σ(k (m̂ − b[a])); m̂ ← clip(m̂ + η (y − p̂), 0, 1), with η = 0.08, m̂₀ = 0.5.

**Partial observability.** The agent never sees θ, λ, ρ, speed or true m, so it cannot know the
state exactly. Observations are noisy summaries of history: a POMDP, not a fully observable MDP.
Possible later fixes: frame stacking or recurrent policies.

## Reward

total = w₁ · Δm / ref + w₂ · 𝟙[p ∈ band] + w₃ · 𝟙[correct] − w₄ · 𝟙[streak ≥ 3] − w₅ · 𝟙[quit]

Defaults: w₁ = 1, ref = 0.05, w₂ = 0.2, band = (0.3, 0.8), w₃ = 0.1, w₄ = 0.3, w₅ = 2.
Every component is logged in `info["reward_components"]`.

Overlap: `challenge` (a property of the chosen difficulty) and `learning_gain` (a property of the
outcome) are correlated; the overlap is intentional and should be ablated in Phase 4.
`learning_gain` and `challenge` use simulator ground truth, so they are simulation-only.

**Reward-hacking risks:** farming easy successes (mitigated by small w₃, the boredom hazard, no
challenge bonus when p > 0.8); playing safe to avoid quitting; oscillating difficulty to reset
streak counters; overfitting to the simulator's exact curves.

## Limitations

Hand-chosen, uncalibrated parameters; one topic; a single skill; no forgetting; stationary
students; synthetic only.

## Interview talking points

- Why a simulator first: safe, cheap, controllable experiments; but results are not real-world evidence.
- Why a POMDP, and what observation design compensates for it.
- Why reward is multi-term, and how each term can be gamed.
- Why truncation and termination are distinct (bootstrapping differs in value targets).
- Seeding: one Gymnasium RNG drives everything, so traces are reproducible.
