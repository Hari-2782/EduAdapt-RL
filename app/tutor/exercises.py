"""Procedural mathematics exercise generator across 5 difficulty levels."""

from __future__ import annotations

import random
import uuid
from dataclasses import dataclass

from app.api.schemas import DIFFICULTY_LABELS


@dataclass(frozen=True)
class MathExercise:
    """One generated math exercise with an integer answer."""

    exercise_id: str
    difficulty: int
    difficulty_label: str
    prompt: str
    answer: int


def generate_exercise(difficulty: int, rng: random.Random | None = None) -> MathExercise:
    """Generate a real math problem for ``difficulty`` in ``0..4``."""
    if not 0 <= difficulty <= 4:
        raise ValueError(f"difficulty must be in 0..4, got {difficulty!r}")
    r = rng or random.Random()
    ex_id = uuid.uuid4().hex[:10]
    label = DIFFICULTY_LABELS[difficulty]

    if difficulty == 0:  # very_easy: single-digit + / -
        a, b = r.randint(1, 9), r.randint(1, 9)
        if r.random() < 0.5:
            prompt, ans = f"{a} + {b} = ?", a + b
        else:
            hi, lo = max(a, b), min(a, b)
            prompt, ans = f"{hi} - {lo} = ?", hi - lo

    elif difficulty == 1:  # easy: 2-digit + / - or basic multiplication
        mode = r.choice(["add", "sub", "mul"])
        if mode == "add":
            a, b = r.randint(12, 50), r.randint(10, 49)
            prompt, ans = f"{a} + {b} = ?", a + b
        elif mode == "sub":
            a = r.randint(25, 80)
            b = r.randint(10, a - 1)
            prompt, ans = f"{a} - {b} = ?", a - b
        else:
            a, b = r.randint(2, 9), r.randint(2, 9)
            prompt, ans = f"{a} × {b} = ?", a * b

    elif difficulty == 2:  # medium: 2-digit × 1-digit, exact division, or 2-step
        mode = r.choice(["mul", "div", "two_step"])
        if mode == "mul":
            a, b = r.randint(11, 25), r.randint(3, 9)
            prompt, ans = f"{a} × {b} = ?", a * b
        elif mode == "div":
            b, q = r.randint(3, 12), r.randint(4, 15)
            prompt, ans = f"{b * q} ÷ {b} = ?", q
        else:
            a, b, c = r.randint(3, 9), r.randint(3, 9), r.randint(5, 20)
            prompt, ans = f"{a} × {b} + {c} = ?", a * b + c

    elif difficulty == 3:  # hard: 1-variable linear equation ax + b = c
        a = r.randint(2, 8)
        x = r.randint(2, 12)
        b = r.randint(3, 18)
        c = a * x + b
        prompt, ans = f"Solve for x: {a}x + {b} = {c}", x

    else:  # very_hard: a(x - b) + c = d or integer percentage
        if r.random() < 0.6:
            a = r.randint(2, 6)
            b = r.randint(2, 7)
            x = r.randint(b + 2, 15)
            c = r.randint(3, 15)
            d = a * (x - b) + c
            prompt, ans = f"Solve for x: {a}(x - {b}) + {c} = {d}", x
        else:
            pct = r.choice([15, 20, 25, 35, 40, 60, 75])
            base = r.choice([40, 60, 80, 120, 160, 200, 240])
            prompt, ans = f"What is {pct}% of {base}?", (pct * base) // 100

    return MathExercise(
        exercise_id=ex_id,
        difficulty=difficulty,
        difficulty_label=label,
        prompt=prompt,
        answer=ans,
    )
