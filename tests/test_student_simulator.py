import dataclasses
import math

import numpy as np
import pytest

from app.simulation.student_profiles import StudentTraits, get_profile, sample_traits
from app.simulation.student_simulator import SimulatorConfig, StudentSimulator

CFG = SimulatorConfig()


def make_sim(seed=0, profile="intermediate", config=CFG):
    rng = np.random.default_rng(seed)
    traits = sample_traits(get_profile(profile), rng)
    return StudentSimulator(traits, config, rng)


def test_probability_bounds_and_monotone_in_difficulty():
    for profile in ("beginner", "intermediate", "advanced"):
        sim = make_sim(profile=profile)
        ps = [sim.success_probability(a) for a in range(5)]
        assert all(CFG.guess_probability <= p <= 1.0 for p in ps)
        assert all(x >= y for x, y in zip(ps, ps[1:], strict=False))


def test_outcomes_within_bounds():
    sim = make_sim(seed=3)
    for i in range(40):
        o = sim.respond(i % 5)
        assert 1 <= o.attempts_used <= CFG.max_attempts
        assert math.isfinite(o.response_time_seconds) and o.response_time_seconds > 0
        assert 0.0 <= o.disengagement_probability <= 1.0
        assert 0.0 <= o.mastery_after <= 1.0


def test_reproducible_with_same_seed():
    actions = [2, 3, 1, 4, 0, 2, 2, 3]
    sim1, sim2 = make_sim(seed=11), make_sim(seed=11)
    t1 = [sim1.respond(x) for x in actions]
    t2 = [sim2.respond(x) for x in actions]
    assert t1 == t2


def test_zero_persistence_gives_up_on_first_failure():
    traits = StudentTraits(0.1, 0.0, 0.1, 1.0, 0.0, 3)
    sim = StudentSimulator(traits, CFG, np.random.default_rng(0))
    for _ in range(30):
        o = sim.respond(4)
        if not o.correct:
            assert o.gave_up and o.attempts_used == 1


def test_invalid_action_raises():
    sim = make_sim()
    for bad in (-1, 5, 2.5, True, "1"):
        with pytest.raises(ValueError):
            sim.respond(bad)


def test_config_validation():
    with pytest.raises(ValueError):
        SimulatorConfig(difficulty_levels=(0.1, 0.1, 0.5, 0.7, 0.9))
    with pytest.raises(ValueError):
        SimulatorConfig(slope=0.0)
    with pytest.raises(ValueError):
        SimulatorConfig(max_attempts=0)
    with pytest.raises(ValueError):
        SimulatorConfig(guess_probability=0.7)
    with pytest.raises(ValueError):
        SimulatorConfig(base_time_seconds=(1.0, 2.0))


def test_dynamics_sanity_medium_beats_very_easy():
    cfg = dataclasses.replace(CFG, base_disengagement_hazard=0.0)

    def mean_final(action):
        finals = []
        for seed in range(50):
            sim = make_sim(seed=seed, config=cfg)
            for _ in range(30):
                sim.respond(action)
            finals.append(sim.mastery)
        return float(np.mean(finals))

    assert mean_final(2) > mean_final(0)
