"""Configurable, interpretable reward for the EduAdapt environment.

Terms (each logged separately):
* learning_gain: w * mastery_gain / reference_gain (can be negative).
* challenge: w if the chosen exercise's success probability lies in ``challenge_band``.
* success: small bonus for a correct answer.
* repeated_failure: penalty when consecutive failures >= threshold.
* disengagement: penalty on the step the student quits.

Notes / caveats:
* The default band (0.3, 0.8) roughly corresponds to a gap of -0.1..+0.1 under the default
  response model, in line with the ZPD target of the learning dynamics.
* learning_gain and challenge read simulator ground truth (true mastery gain, true p). These
  are unavailable in production; this is a simulation-only reward.
* challenge correlates with learning_gain (both favour well-matched difficulty); the overlap
  is intentional but should be ablated in Phase 4.
* Reward hacking risks: farming easy successes, avoiding any risk of quitting, oscillating
  difficulty to reset streak counters, overfitting the simulator's exact curves.
* This reward is an experimental proxy, not a validated measure of educational value.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass


@dataclass(frozen=True)
class RewardConfig:
    w_learning_gain: float = 1.0
    reference_gain: float = 0.05
    w_challenge: float = 0.2
    challenge_band: tuple[float, float] = (0.3, 0.8)
    w_success: float = 0.1
    w_repeated_failure: float = 0.3
    repeated_failure_threshold: int = 3
    w_disengagement: float = 2.0

    def __post_init__(self) -> None:
        for name in (
            "w_learning_gain",
            "w_challenge",
            "w_success",
            "w_repeated_failure",
            "w_disengagement",
        ):
            value = getattr(self, name)
            if not math.isfinite(value) or value < 0:
                raise ValueError(f"{name} must be finite and >= 0")
        if not math.isfinite(self.reference_gain) or self.reference_gain <= 0:
            raise ValueError("reference_gain must be finite and > 0")
        lo, hi = self.challenge_band
        if not (0.0 <= lo < hi <= 1.0):
            raise ValueError("challenge_band must satisfy 0 <= low < high <= 1")
        if (
            isinstance(self.repeated_failure_threshold, bool)
            or not isinstance(self.repeated_failure_threshold, int)
            or self.repeated_failure_threshold < 1
        ):
            raise ValueError("repeated_failure_threshold must be an integer >= 1")


@dataclass(frozen=True)
class RewardBreakdown:
    learning_gain: float
    challenge: float
    success: float
    repeated_failure: float
    disengagement: float
    total: float

    def as_dict(self) -> dict[str, float]:
        return asdict(self)


def compute_reward(
    mastery_gain: float,
    p_correct: float,
    correct: bool,
    consecutive_incorrect: int,
    disengaged: bool,
    config: RewardConfig,
) -> RewardBreakdown:
    lo, hi = config.challenge_band
    learning = config.w_learning_gain * mastery_gain / config.reference_gain
    challenge = config.w_challenge if lo <= p_correct <= hi else 0.0
    success = config.w_success if correct else 0.0
    repeated = (
        -config.w_repeated_failure
        if consecutive_incorrect >= config.repeated_failure_threshold
        else 0.0
    )
    disengagement = -config.w_disengagement if disengaged else 0.0
    total = learning + challenge + success + repeated + disengagement
    return RewardBreakdown(
        learning_gain=float(learning),
        challenge=float(challenge),
        success=float(success),
        repeated_failure=float(repeated),
        disengagement=float(disengagement),
        total=float(total),
    )
