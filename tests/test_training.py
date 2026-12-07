"""Trainer reproduces run_q_learning, and splitting the days into sessions changes nothing."""

import numpy as np
import pytest

from lab08_core import run_q_learning
from shoplearn import GAMMA
from shoplearn.learners import epsilon_greedy, q_update
from shoplearn.training import Settings, Trainer


def reference_q(settings: Settings, days: int) -> np.ndarray:
    """The table run_q_learning ends with: caught through the update function it calls."""
    seen = {}

    def spy(q, *args):
        seen["q"] = q
        q_update(q, *args)

    run_q_learning(settings.params, GAMMA, days, settings.seed, epsilon_greedy, spy,
                   settings.alpha, settings.half_life, settings.epsilon)
    return seen["q"]


@pytest.mark.parametrize("fee,seed,days", [(0, 0, 250), (200, 3, 1234), (50, 7, 3000)])
def test_trainer_matches_run_q_learning_bit_for_bit(fee, seed, days):
    settings = Settings(fee=fee, seed=seed)
    trainer = Trainer.new(settings)
    trainer.train(days)
    assert np.array_equal(trainer.q, reference_q(settings, days))
    assert trainer.days_trained == days


def test_trainer_matches_with_other_settings():
    settings = Settings(fee=100, seed=1, alpha=0.3, half_life=float("inf"), epsilon=0.05)
    trainer = Trainer.new(settings)
    trainer.train(777)
    assert np.array_equal(trainer.q, reference_q(settings, 777))


@pytest.mark.parametrize("cut", [1, 99, 100, 101, 250])
def test_two_sessions_in_memory_equal_one(cut):
    settings = Settings(fee=200, seed=5)
    once = Trainer.new(settings)
    once.train(400)
    split = Trainer.new(settings)
    split.train(cut)
    split.train(400 - cut)
    assert np.array_equal(once.q, split.q)


def test_settings_reject_values_out_of_range():
    for bad in ({"fee": -1}, {"seed": -1}, {"alpha": 0.0}, {"alpha": 1.5},
                {"half_life": 0.0}, {"epsilon": -0.1}, {"epsilon": 1.1}):
        with pytest.raises(ValueError):
            Settings(**{"fee": 0, "seed": 0, **bad})
