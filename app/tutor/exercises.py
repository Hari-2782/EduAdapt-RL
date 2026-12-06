"""Procedural math exercise generator across 4 topics × 5 difficulty levels.

Every generated exercise has an exact integer answer, a deterministic hint, and a
step-by-step worked solution.
"""

from __future__ import annotations

import random
import uuid
from dataclasses import dataclass

from app.api.schemas import DIFFICULTY_LABELS
from app.knowledge.bkt import TOPICS


@dataclass(frozen=True)
class MathExercise:
    """One generated math exercise with an exact integer answer."""

    exercise_id: str
    topic: str
    difficulty: int
    difficulty_label: str
    prompt: str
    answer: int
    hint: str
    worked_solution: str


def _gen_arithmetic(difficulty: int, r: random.Random) -> tuple[str, int, str, str]:
    if difficulty == 0:
        a, b = r.randint(1, 9), r.randint(1, 9)
        if r.random() < 0.5:
            return (
                f"{a} + {b} = ?",
                a + b,
                "Count up from the larger number.",
                f"{a} + {b} = {a + b}",
            )
        hi, lo = max(a, b), min(a, b)
        return (
            f"{hi} - {lo} = ?",
            hi - lo,
            f"Ask: what plus {lo} equals {hi}?",
            f"{hi} - {lo} = {hi - lo}",
        )
    if difficulty == 1:
        a, b = r.randint(12, 48), r.randint(11, 45)
        return (
            f"{a} + {b} = ?",
            a + b,
            "Add the tens first, then the ones.",
            f"({a // 10 * 10} + {b // 10 * 10}) + ({a % 10} + {b % 10}) = {a + b}",
        )
    if difficulty == 2:
        a, b = r.randint(11, 24), r.randint(3, 9)
        tens, ones = (a // 10) * 10, a % 10
        return (
            f"{a} × {b} = ?",
            a * b,
            f"Split {a} into {tens} + {ones} and multiply each by {b}.",
            f"({tens} × {b}) + ({ones} × {b}) = {tens * b} + {ones * b} = {a * b}",
        )
    if difficulty == 3:
        a, b, c = r.randint(4, 12), r.randint(3, 9), r.randint(6, 25)
        return (
            f"{a} × {b} + {c} = ?",
            a * b + c,
            "Multiply before adding (order of operations).",
            f"{a} × {b} = {a * b}; {a * b} + {c} = {a * b + c}",
        )
    a, b, c, d = r.randint(5, 12), r.randint(4, 9), r.randint(3, 7), r.randint(2, 6)
    ans = a * b - c * d
    return (
        f"{a} × {b} - {c} × {d} = ?",
        ans,
        "Compute both products first, then subtract.",
        f"{a} × {b} = {a * b} and {c} × {d} = {c * d}; {a * b} - {c * d} = {ans}",
    )


def _gen_fractions(difficulty: int, r: random.Random) -> tuple[str, int, str, str]:
    if difficulty == 0:
        k = r.randint(2, 9)
        whole = 2 * k
        return (
            f"What is 1/2 of {whole}?",
            k,
            "1/2 of a number means divide by 2.",
            f"{whole} ÷ 2 = {k}",
        )
    if difficulty == 1:
        den = r.choice([3, 4, 5])
        num = r.randint(2, den - 1)
        mult = r.randint(2, 6)
        whole = den * mult
        ans = num * mult
        return (
            f"What is {num}/{den} of {whole}?",
            ans,
            f"First divide {whole} by {den}, then multiply by {num}.",
            f"{whole} ÷ {den} = {mult}; {mult} × {num} = {ans}",
        )
    if difficulty == 2:
        den = r.choice([3, 4, 5, 6])
        ans = r.randint(4, 15)
        return (
            f"Solve for x: x / {den} = {ans}",
            den * ans,
            f"Multiply both sides by {den}.",
            f"x = {ans} × {den} = {den * ans}",
        )
    if difficulty == 3:
        den = r.choice([3, 4, 5])
        num = r.randint(2, den - 1)
        x = den * r.randint(2, 6)
        b = r.randint(2, 10)
        rhs = (num * x) // den + b
        return (
            f"Solve for x: ({num}/{den})x + {b} = {rhs}",
            x,
            f"Subtract {b} first, then multiply by {den}/{num}.",
            f"({num}/{den})x = {rhs - b} ⇒ x = ({rhs - b} × {den}) ÷ {num} = {x}",
        )
    den = r.choice([3, 4, 5])
    num = r.randint(2, den - 1)
    b = r.randint(2, 6)
    x = b + den * r.randint(2, 5)
    rhs = (num * (x - b)) // den
    return (
        f"Solve for x: ({num}/{den})(x - {b}) = {rhs}",
        x,
        f"Multiply both sides by {den}/{num}, then add {b}.",
        f"x - {b} = ({rhs} × {den}) ÷ {num} = {x - b} ⇒ x = {x}",
    )


def _gen_algebra(difficulty: int, r: random.Random) -> tuple[str, int, str, str]:
    if difficulty == 0:
        x, b = r.randint(2, 10), r.randint(1, 9)
        return (
            f"Solve for x: x + {b} = {x + b}",
            x,
            f"Subtract {b} from both sides.",
            f"x = {x + b} - {b} = {x}",
        )
    if difficulty == 1:
        a, x = r.randint(2, 9), r.randint(2, 10)
        return (
            f"Solve for x: {a}x = {a * x}",
            x,
            f"Divide both sides by {a}.",
            f"x = {a * x} ÷ {a} = {x}",
        )
    if difficulty == 2:
        a, x, b = r.randint(2, 6), r.randint(2, 10), r.randint(2, 12)
        c = a * x + b
        return (
            f"Solve for x: {a}x + {b} = {c}",
            x,
            f"Subtract {b} from {c}, then divide by {a}.",
            f"{a}x = {c - b} ⇒ x = {c - b} ÷ {a} = {x}",
        )
    if difficulty == 3:
        a, b, x, c = r.randint(2, 5), r.randint(2, 6), r.randint(4, 12), r.randint(3, 12)
        d = a * (x - b) + c
        return (
            f"Solve for x: {a}(x - {b}) + {c} = {d}",
            x,
            f"Subtract {c}, divide by {a}, then add {b}.",
            f"{a}(x - {b}) = {d - c} ⇒ x - {b} = {x - b} ⇒ x = {x}",
        )
    a = r.randint(4, 9)
    c = r.randint(1, a - 2)
    x = r.randint(2, 10)
    b = r.randint(2, 12)
    d = (a - c) * x + b
    return (
        f"Solve for x: {a}x + {b} = {c}x + {d}",
        x,
        f"Collect x terms on the left ({a}x - {c}x) and constants on the right.",
        f"{a - c}x = {d - b} ⇒ x = {(d - b) // (a - c)}",
    )


def _gen_percentages(difficulty: int, r: random.Random) -> tuple[str, int, str, str]:
    if difficulty == 0:
        base = r.choice([20, 40, 60, 80, 100, 120])
        return (
            f"What is 50% of {base}?",
            base // 2,
            "50% means half (divide by 2).",
            f"{base} ÷ 2 = {base // 2}",
        )
    if difficulty == 1:
        pct = r.choice([10, 20, 25])
        base = r.choice([40, 60, 80, 100, 120, 200])
        ans = (pct * base) // 100
        return (
            f"What is {pct}% of {base}?",
            ans,
            "Find 10% (divide by 10) or convert the percentage to a simple fraction.",
            f"({pct} ÷ 100) × {base} = {ans}",
        )
    if difficulty == 2:
        pct = r.choice([15, 30, 35, 40, 60, 75])
        base = r.choice([40, 60, 80, 120, 160, 200])
        ans = (pct * base) // 100
        return (
            f"What is {pct}% of {base}?",
            ans,
            f"Compute 10% of {base} = {base // 10}, then scale to {pct}%.",
            f"({pct} × {base}) ÷ 100 = {ans}",
        )
    if difficulty == 3:
        pct = r.choice([10, 20, 25, 50])
        base = r.choice([40, 60, 80, 100, 120])
        inc = (pct * base) // 100
        return (
            f"Increase {base} by {pct}%.",
            base + inc,
            f"Find {pct}% of {base}, then add it to {base}.",
            f"{pct}% of {base} = {inc}; {base} + {inc} = {base + inc}",
        )
    pct = r.choice([20, 25, 50])
    ans = r.choice([40, 60, 80, 100, 120])
    part = (pct * ans) // 100
    return (
        f"{pct}% of a number is {part}. What is the number?",
        ans,
        f"Divide {part} by {pct}/100.",
        f"{part} ÷ ({pct} / 100) = {ans}",
    )


_GENERATORS = {
    "arithmetic": _gen_arithmetic,
    "fractions": _gen_fractions,
    "algebra": _gen_algebra,
    "percentages": _gen_percentages,
}


def generate_exercise(
    difficulty: int,
    topic: str = "arithmetic",
    rng: random.Random | None = None,
) -> MathExercise:
    """Generate a real math problem for ``topic`` and ``difficulty`` in ``0..4``."""
    if not 0 <= difficulty <= 4:
        raise ValueError(f"difficulty must be in 0..4, got {difficulty!r}")
    if topic not in _GENERATORS:
        raise ValueError(f"Unknown topic {topic!r}. Valid topics: {TOPICS}")

    r = rng or random.Random()
    prompt, ans, hint, worked = _GENERATORS[topic](difficulty, r)
    return MathExercise(
        exercise_id=uuid.uuid4().hex[:10],
        topic=topic,
        difficulty=difficulty,
        difficulty_label=DIFFICULTY_LABELS[difficulty],
        prompt=prompt,
        answer=ans,
        hint=hint,
        worked_solution=worked,
    )


def diagnose_misconception(exercise: MathExercise, user_answer: int | None) -> str:
    """Return a deterministic diagnostic message explaining a likely mistake."""
    if user_answer is None:
        return "Skipped — review the worked steps below."
    diff = user_answer - exercise.answer
    if user_answer == -exercise.answer and exercise.answer != 0:
        return "Sign error: your magnitude is right, but the +/- sign is flipped."
    if exercise.topic == "fractions":
        return (
            "Check the fraction step: divide by the denominator first, "
            "then multiply by the numerator."
        )
    if exercise.topic == "percentages":
        return (
            "Check the percentage conversion: divide by 100 before multiplying (or find 10% first)."
        )
    if exercise.topic == "algebra":
        return "Check how you isolated x: undo addition/subtraction before dividing."
    if abs(diff) <= 2:
        return f"Very close (off by {abs(diff)}) — double-check your arithmetic."
    return "Check the operation order and each intermediate calculation step."
