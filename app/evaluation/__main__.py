"""CLI for Phase 4 baseline comparison, held-out evaluation, and reward ablation."""

from __future__ import annotations

import argparse
import json
from collections.abc import Callable
from dataclasses import asdict, replace
from pathlib import Path

from app.agent.dqn import DQNAgent
from app.evaluation.baselines import (
    FixedDifficultyPolicy,
    Policy,
    RandomPolicy,
    RuleBasedAdaptivePolicy,
)
from app.evaluation.evaluator import (
    HELD_OUT_PROFILES,
    compare_policies,
    format_comparison_table,
)
from app.rl.environment import EnvConfig
from app.rl.reward import RewardConfig


def _build_policies(checkpoint: str | None) -> dict[str, Callable[[int], Policy]]:
    policies: dict[str, Callable[[int], Policy]] = {
        "random": lambda s: RandomPolicy(seed=s),
        "fixed_very_easy": lambda _s: FixedDifficultyPolicy(0),
        "fixed_medium": lambda _s: FixedDifficultyPolicy(2),
        "fixed_very_hard": lambda _s: FixedDifficultyPolicy(4),
        "rule_based": lambda _s: RuleBasedAdaptivePolicy(),
    }
    if checkpoint is not None:
        loaded = DQNAgent.load_checkpoint(checkpoint)
        policies["dqn"] = lambda _s, agent=loaded: agent
    return policies


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate baselines and DQN on EduAdaptEnv.")
    parser.add_argument("--checkpoint", default=None, help="Optional DQN checkpoint (.pt).")
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    parser.add_argument("--episodes-per-seed", type=int, default=30)
    parser.add_argument(
        "--ablate-challenge",
        action="store_true",
        help="Also run evaluation with w_challenge=0.0.",
    )
    parser.add_argument("--output", default=None, help="Optional JSON output path.")
    args = parser.parse_args()

    policies = _build_policies(args.checkpoint)
    env_cfg = EnvConfig()

    standard = compare_policies(
        policies, env_cfg, seeds=args.seeds, episodes_per_seed=args.episodes_per_seed
    )
    held_out = compare_policies(
        policies,
        env_cfg,
        seeds=args.seeds,
        episodes_per_seed=args.episodes_per_seed,
        held_out_profiles=HELD_OUT_PROFILES,
    )

    print("=== Standard Profiles (mean ± std across seeds) ===")
    print(format_comparison_table(standard))
    print("\n=== Held-Out Profiles (mean ± std across seeds) ===")
    print(format_comparison_table(held_out))

    payload: dict[str, object] = {
        "synthetic": True,
        "seeds": args.seeds,
        "episodes_per_seed": args.episodes_per_seed,
        "standard": {k: asdict(v) for k, v in standard.items()},
        "held_out": {k: asdict(v) for k, v in held_out.items()},
    }

    if args.ablate_challenge:
        ablated_cfg = EnvConfig(reward=replace(RewardConfig(), w_challenge=0.0))
        ablated = compare_policies(
            policies, ablated_cfg, seeds=args.seeds, episodes_per_seed=args.episodes_per_seed
        )
        print("\n=== Reward Ablation: w_challenge=0.0 (Standard Profiles) ===")
        print(format_comparison_table(ablated))
        payload["ablation_no_challenge"] = {k: asdict(v) for k, v in ablated.items()}

    if args.output is not None:
        out_path = Path(args.output)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        print(f"\nSaved report -> {out_path}")

    print("\nSynthetic simulation — not evidence of real learning outcomes.")


if __name__ == "__main__":
    main()
