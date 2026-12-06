"""Baseline policies and multi-seed evaluation harness."""

from app.evaluation.baselines import (
    BKTAdaptivePolicy,
    FixedDifficultyPolicy,
    Policy,
    RandomPolicy,
    RuleBasedAdaptivePolicy,
)
from app.evaluation.evaluator import (
    HELD_OUT_PROFILES,
    MetricStats,
    PolicyEvalReport,
    compare_policies,
    compute_action_entropy,
    evaluate_policy_across_seeds,
    format_comparison_table,
)

__all__ = [
    "HELD_OUT_PROFILES",
    "BKTAdaptivePolicy",
    "FixedDifficultyPolicy",
    "MetricStats",
    "Policy",
    "PolicyEvalReport",
    "RandomPolicy",
    "RuleBasedAdaptivePolicy",
    "compare_policies",
    "compute_action_entropy",
    "evaluate_policy_across_seeds",
    "format_comparison_table",
]
