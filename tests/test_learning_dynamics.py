import itertools

import numpy as np
import pytest

from app.simulation.learning_dynamics import LearningDynamicsConfig, update_mastery, zpd_weight

CFG = LearningDynamicsConfig()


def test_mastery_stays_in_bounds_over_grid():
    grid = np.linspace(0.0, 1.0, 11)
    for m, d, correct, gave_up, lr, consec in itertools.product(
        grid, grid, [True, False], [True, False], [0.01, 0.2, 0.5], [0, 2, 10]
    ):
        out = update_mastery(
            float(m), float(d), correct, gave_up and not correct, lr, consec, 2, CFG
        )
        assert 0.0 <= out <= 1.0


def test_zpd_peaks_at_target_gap():
    peak = zpd_weight(CFG.target_gap, CFG.target_gap, CFG.zpd_width)
    assert peak == pytest.approx(1.0)
    assert zpd_weight(-0.3, CFG.target_gap, CFG.zpd_width) < peak
    assert zpd_weight(0.5, CFG.target_gap, CFG.zpd_width) < peak


def test_gave_up_gives_no_change_without_frustration():
    out = update_mastery(0.4, 0.5, False, True, 0.1, 1, 3, CFG)
    assert out == pytest.approx(0.4)


def test_correct_gain_exceeds_struggle_gain():
    correct = update_mastery(0.4, 0.5, True, False, 0.1, 0, 3, CFG)
    struggle = update_mastery(0.4, 0.5, False, False, 0.1, 1, 3, CFG)
    assert correct > struggle > 0.4


def test_worked_example():
    assert update_mastery(0.4, 0.5, True, False, 0.1, 0, 3, CFG) == pytest.approx(0.46)


def test_frustration_decay_only_beyond_tolerance():
    at_tol = update_mastery(0.5, 0.9, False, True, 0.1, 3, 3, CFG)
    beyond = update_mastery(0.5, 0.9, False, True, 0.1, 4, 3, CFG)
    assert at_tol == pytest.approx(0.5)
    assert beyond == pytest.approx(0.5 - CFG.frustration_decay * 0.5)


def test_invalid_inputs_raise():
    with pytest.raises(ValueError):
        update_mastery(1.2, 0.5, True, False, 0.1, 0, 3, CFG)
    with pytest.raises(ValueError):
        update_mastery(0.5, -0.1, True, False, 0.1, 0, 3, CFG)
    with pytest.raises(ValueError):
        LearningDynamicsConfig(zpd_width=0.0)
    with pytest.raises(ValueError):
        LearningDynamicsConfig(correct_factor=1.5)
    with pytest.raises(ValueError):
        LearningDynamicsConfig(frustration_decay=float("nan"))
