"""Multi-seed policy evaluation, diversity metrics, and held-out synthetic profiles."""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass

import numpy as np

from app.evaluation.baselines import Policy
from app.rl.environment import EduAdaptEnv, EnvConfig
from app.simulation.student_profiles import ParameterRange, StudentProfile
from app.simulation.student_simulator import NUM_ACTIONS

HELD_OUT_PROFILES: tuple[StudentProfile, ...] = (
    StudentProfile(
        name="struggling_persistent",
        initial_mastery=ParameterRange(0.10, 0.25),
        ability=ParameterRange(-0.12, -0.02),
        learning_rate=ParameterRange(0.07, 0.13),
        speed=ParameterRange(1.1, 1.5),
        persistence=ParameterRange(0.75, 0.95),
        frustration_tolerance=4,
    ),
    StudentProfile(
        name="fast_impatient",
        initial_mastery=ParameterRange(0.50, 0.70),
        ability=ParameterRange(0.02, 0.12),
        learning_rate=ParameterRange(0.09, 0.16),
        speed=ParameterRange(0.65, 0.85),
        persistence=ParameterRange(0.25, 0.45),
        frustration_tolerance=1,
    ),
    StudentProfile(
        name="moderate_variable",
        initial_mastery=ParameterRange(0.25, 0.65),
        ability=ParameterRange(-0.08, 0.08),
        learning_rate=ParameterRange(0.06, 0.18),
        speed=ParameterRange(0.8, 1.3),
        persistence=ParameterRange(0.45, 0.75),
        frustration_tolerance=2,
    ),
)


@dataclass(frozen=True)
class MetricStats:
    """Mean and standard deviation across evaluation seeds."""

    mean: float
    std: float


@dataclass(frozen=True)
class PolicyEvalReport:
    """Aggregated multi-seed evaluation report for one policy."""

    policy_name: str
    num_seeds: int
    episodes_per_seed: int
    total_return: MetricStats
    mastery_gain: MetricStats
    success_rate: MetricStats
    challenge_appropriateness: MetricStats
    repeated_failure_rate: MetricStats
    disengagement_rate: MetricStats
    episode_length: MetricStats
    action_entropy: MetricStats
    unique_actions: MetricStats


def compute_action_entropy(action_counts: np.ndarray) -> float:
    """Shannon entropy (nats) of the discrete action distribution."""
    total = float(np.sum(action_counts))
    if total <= 0.0:
        return 0.0
    probs = action_counts[action_counts > 0] / total
    return float(-np.sum(probs * np.log(probs)))


def _stats(values: list[float]) -> MetricStats:
    arr = np.asarray(values, dtype=np.float64)
    return MetricStats(mean=float(np.mean(arr)), std=float(np.std(arr)))


def evaluate_policy_across_seeds(
    policy_name: str,
    policy_factory: Callable[[int], Policy],
    env_config: EnvConfig,
    seeds: Sequence[int],
    episodes_per_seed: int,
    *,
    held_out_profiles: Sequence[StudentProfile] | None = None,
) -> PolicyEvalReport:
    """Evaluate a policy over multiple seeds, reporting mean and std across seeds."""
    if not seeds:
        raise ValueError("seeds must be non-empty")
    if episodes_per_seed < 1:
        raise ValueError("episodes_per_seed must be >= 1")

    lo, hi = env_config.reward.challenge_band
    env = EduAdaptEnv(env_config)

    seed_returns: list[float] = []
    seed_gains: list[float] = []
    seed_success: list[float] = []
    seed_challenge: list[float] = []
    seed_rep_fail: list[float] = []
    seed_disengaged: list[float] = []
    seed_lengths: list[float] = []
    seed_entropies: list[float] = []
    seed_unique: list[float] = []

    for seed in seeds:
        policy = policy_factory(seed)
        ep_returns: list[float] = []
        ep_gains: list[float] = []
        ep_lengths: list[int] = []
        disengaged_eps = 0
        total_steps = 0
        correct_steps = 0
        in_band_steps = 0
        rep_fail_steps = 0
        action_counts = np.zeros(NUM_ACTIONS, dtype=np.int64)

        for ep in range(episodes_per_seed):
            ep_seed = seed * 10_000 + ep
            options = None
            if held_out_profiles:
                profile = held_out_profiles[ep % len(held_out_profiles)]
                options = {"profile": profile}

            obs, info = env.reset(seed=ep_seed, options=options)
            start_mastery = float(info["eval"]["true_mastery"])
            end_mastery = start_mastery
            ep_return = 0.0
            ep_steps = 0
            terminated = False
            truncated = False

            while not (terminated or truncated):
                action = int(policy.select_action(obs, evaluate=True))
                obs, reward, terminated, truncated, info = env.step(action)
                ep_return += reward
                ep_steps += 1
                total_steps += 1
                action_counts[action] += 1

                if info["correct"]:
                    correct_steps += 1
                p_corr = float(info["eval"]["p_correct"])
                if lo <= p_corr <= hi:
                    in_band_steps += 1
                if info["reward_components"]["repeated_failure"] < 0.0:
                    rep_fail_steps += 1
                end_mastery = float(info["eval"]["true_mastery"])

            if terminated:
                disengaged_eps += 1
            ep_returns.append(ep_return)
            ep_gains.append(end_mastery - start_mastery)
            ep_lengths.append(ep_steps)

        seed_returns.append(float(np.mean(ep_returns)))
        seed_gains.append(float(np.mean(ep_gains)))
        seed_lengths.append(float(np.mean(ep_lengths)))
        seed_disengaged.append(float(disengaged_eps / episodes_per_seed))
        seed_success.append(float(correct_steps / total_steps) if total_steps else 0.0)
        seed_challenge.append(float(in_band_steps / total_steps) if total_steps else 0.0)
        seed_rep_fail.append(float(rep_fail_steps / total_steps) if total_steps else 0.0)
        seed_entropies.append(compute_action_entropy(action_counts))
        seed_unique.append(float(np.sum(action_counts > 0)))

    return PolicyEvalReport(
        policy_name=policy_name,
        num_seeds=len(seeds),
        episodes_per_seed=episodes_per_seed,
        total_return=_stats(seed_returns),
        mastery_gain=_stats(seed_gains),
        success_rate=_stats(seed_success),
        challenge_appropriateness=_stats(seed_challenge),
        repeated_failure_rate=_stats(seed_rep_fail),
        disengagement_rate=_stats(seed_disengaged),
        episode_length=_stats(seed_lengths),
        action_entropy=_stats(seed_entropies),
        unique_actions=_stats(seed_unique),
    )


def compare_policies(
    policies: dict[str, Callable[[int], Policy]],
    env_config: EnvConfig,
    seeds: Sequence[int] = (0, 1, 2, 3, 4),
    episodes_per_seed: int = 30,
    *,
    held_out_profiles: Sequence[StudentProfile] | None = None,
) -> dict[str, PolicyEvalReport]:
    """Evaluate a dictionary of named policies across the same seeds."""
    return {
        name: evaluate_policy_across_seeds(
            policy_name=name,
            policy_factory=factory,
            env_config=env_config,
            seeds=seeds,
            episodes_per_seed=episodes_per_seed,
            held_out_profiles=held_out_profiles,
        )
        for name, factory in policies.items()
    }


def format_comparison_table(reports: dict[str, PolicyEvalReport]) -> str:
    """Format a readable multi-seed comparison table (mean ± std)."""
    header = (
        f"{'Policy':<16} {'Return':>15} {'MasteryGain':>15} "
        f"{'Success':>13} {'InBand':>13} {'Diseng':>13} {'Entropy':>13}"
    )
    lines = [header, "-" * len(header)]
    for name, r in reports.items():
        ret = f"{r.total_return.mean:+.2f}±{r.total_return.std:.2f}"
        gain = f"{r.mastery_gain.mean:+.3f}±{r.mastery_gain.std:.3f}"
        succ = f"{r.success_rate.mean * 100:.1f}±{r.success_rate.std * 100:.1f}%"
        ca = r.challenge_appropriateness
        band = f"{ca.mean * 100:.1f}±{ca.std * 100:.1f}%"
        dis = f"{r.disengagement_rate.mean * 100:.1f}±{r.disengagement_rate.std * 100:.1f}%"
        ent = f"{r.action_entropy.mean:.2f}±{r.action_entropy.std:.2f}"
        if not math.isfinite(r.total_return.mean):
            ret = "nan"
        lines.append(f"{name:<16} {ret:>15} {gain:>15} {succ:>13} {band:>13} {dis:>13} {ent:>13}")
    return "\n".join(lines)
