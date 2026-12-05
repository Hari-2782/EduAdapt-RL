import numpy as np
import pytest

from app.simulation.student_profiles import (
    PROFILE_PRESETS,
    ParameterRange,
    StudentTraits,
    get_profile,
    sample_traits,
)

VALID = dict(
    initial_mastery=0.3,
    ability=0.0,
    learning_rate=0.1,
    speed=1.0,
    persistence=0.5,
    frustration_tolerance=3,
)


@pytest.mark.parametrize("name", ["beginner", "intermediate", "advanced"])
def test_presets_exist_and_sample_valid_traits(name):
    profile = get_profile(name)
    rng = np.random.default_rng(0)
    for _ in range(50):
        traits = sample_traits(profile, rng)
        assert isinstance(traits, StudentTraits)
        assert 0.0 <= traits.initial_mastery <= 1.0


def test_all_three_presets_present():
    assert set(PROFILE_PRESETS) >= {"beginner", "intermediate", "advanced"}


def test_unknown_profile_raises():
    with pytest.raises(ValueError, match="Unknown profile"):
        get_profile("expert")


def test_invalid_ranges_raise():
    with pytest.raises(ValueError):
        ParameterRange(0.5, 0.1)
    with pytest.raises(ValueError):
        ParameterRange(float("nan"), 1.0)


@pytest.mark.parametrize(
    "override",
    [
        {"learning_rate": 0.0},
        {"persistence": 1.5},
        {"frustration_tolerance": 0},
        {"frustration_tolerance": True},
        {"speed": 0.0},
        {"initial_mastery": -0.1},
        {"ability": float("inf")},
    ],
)
def test_invalid_traits_raise(override):
    with pytest.raises(ValueError):
        StudentTraits(**{**VALID, **override})


def test_same_seed_same_traits():
    profile = get_profile("intermediate")
    a = sample_traits(profile, np.random.default_rng(7))
    b = sample_traits(profile, np.random.default_rng(7))
    assert a == b
