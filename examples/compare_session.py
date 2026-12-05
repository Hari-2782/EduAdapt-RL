"""Side-by-side synthetic session demo comparing policies on the same student seed."""

from __future__ import annotations

import argparse

from app.agent.dqn import DQNAgent
from app.evaluation.baselines import FixedDifficultyPolicy, Policy, RuleBasedAdaptivePolicy
from app.rl.environment import EduAdaptEnv


def _run_episode(
    name: str,
    policy: Policy,
    seed: int,
    profile: str,
) -> None:
    env = EduAdaptEnv()
    obs, info = env.reset(seed=seed, options={"profile": profile})
    start_m = float(info["eval"]["true_mastery"])
    total_reward = 0.0
    terminated = False
    truncated = False
    steps = 0
    actions: list[int] = []
    correct_count = 0

    while not (terminated or truncated):
        action = int(policy.select_action(obs, evaluate=True))
        obs, reward, terminated, truncated, info = env.step(action)
        actions.append(action)
        total_reward += reward
        steps += 1
        if info["correct"]:
            correct_count += 1

    end_m = float(info["eval"]["true_mastery"])
    end_reason = "disengaged" if terminated else "time_limit"
    print(
        f"{name:<16} | steps={steps:2d} ({end_reason:<10}) | "
        f"mastery {start_m:.3f}->{end_m:.3f} ({end_m - start_m:+.3f}) | "
        f"acc={correct_count / steps:.0%} | return={total_reward:+6.2f} | "
        f"actions={actions}"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--profile", choices=["beginner", "intermediate", "advanced"], default="beginner"
    )
    parser.add_argument("--checkpoint", default=None, help="Optional DQN checkpoint (.pt).")
    args = parser.parse_args()

    print(f"=== Synthetic Session Comparison (seed={args.seed}, profile={args.profile}) ===")
    _run_episode("fixed_very_easy", FixedDifficultyPolicy(0), args.seed, args.profile)
    _run_episode("fixed_medium", FixedDifficultyPolicy(2), args.seed, args.profile)
    _run_episode("rule_based", RuleBasedAdaptivePolicy(), args.seed, args.profile)
    if args.checkpoint:
        agent = DQNAgent.load_checkpoint(args.checkpoint)
        _run_episode("dqn", agent, args.seed, args.profile)
    print("Synthetic simulation — not evidence of real learning outcomes.")


if __name__ == "__main__":
    main()
