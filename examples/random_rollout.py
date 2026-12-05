"""Minimal runnable example: one random-policy episode on synthetic data."""

from __future__ import annotations

import argparse

from app.rl import EduAdaptEnv


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--profile", choices=["beginner", "intermediate", "advanced"], default=None)
    args = parser.parse_args()

    env = EduAdaptEnv()
    options = {"profile": args.profile} if args.profile else None
    obs, info = env.reset(seed=args.seed, options=options)
    env.action_space.seed(args.seed)
    print(f"profile={info['profile']} (synthetic student)")
    print("step action correct attempts reward est_mastery true_mastery(eval-only)")

    total, terminated, truncated = 0.0, False, False
    while not (terminated or truncated):
        action = int(env.action_space.sample())
        obs, reward, terminated, truncated, info = env.step(action)
        total += reward
        print(
            f"{info['step']:4d} {action:6d} {str(info['correct']):7s} {info['attempts_used']:8d} "
            f"{reward:+7.3f} {obs[0]:11.3f} {info['eval']['true_mastery']:.3f}"
        )
    end = "terminated (disengaged)" if terminated else "truncated (time limit)"
    print(f"episode {end}; steps={info['step']}; return={total:.3f}")
    print("Synthetic simulation — not evidence of real learning outcomes.")


if __name__ == "__main__":
    main()
