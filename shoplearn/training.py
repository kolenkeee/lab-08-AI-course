"""Q-learning that can stop after any day and continue later exactly where it stopped.

``Trainer`` runs the same loop as ``lab08_core.run_q_learning`` (same seeds, same step-size
schedule, same reset after a 100-day episode), but keeps everything that loop needs between
days in one object, so the loop can be cut into several sessions without changing the result.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from lab08_core import InventoryEnv, ShopParams, greedy_policy, legal_mask
from shoplearn import GAMMA
from shoplearn.learners import epsilon_greedy, q_update


@dataclass(frozen=True)
class Settings:
    """What defines one training run. All of it must match when a run is resumed."""

    fee: int
    seed: int
    alpha: float = 0.5
    half_life: float = 50.0
    epsilon: float = 0.2

    def __post_init__(self) -> None:
        if self.fee < 0:
            raise ValueError("fee must be an integer >= 0")
        if self.seed < 0:
            raise ValueError("seed must be an integer >= 0")
        if not 0.0 < self.alpha <= 1.0:
            raise ValueError("alpha must be in (0, 1]")
        if not (self.half_life > 0 and not math.isnan(self.half_life)):
            raise ValueError("half-life must be > 0 (inf is allowed)")
        if not 0.0 <= self.epsilon <= 1.0:
            raise ValueError("epsilon must be in [0, 1]")

    @property
    def params(self) -> ShopParams:
        return ShopParams(order_fixed_cost=self.fee)


class Trainer:
    """The state of one Q-learning run between two days.

    Attributes:
        settings: fee, seed, alpha, half-life, epsilon.
        q: the table, shape (11, 11), ``-inf`` for orders that do not fit.
        visits: how often each (state, order) pair has been updated (sets the step size).
        env: the shop, with its demand stream.
        agent_rng: the generator of the agent's own exploration.
        state: the stock on the shelf this morning.
        days_trained: days played over all sessions.
    """

    def __init__(self, settings: Settings, q: np.ndarray, visits: np.ndarray, env: InventoryEnv,
                 agent_rng: np.random.Generator, state: int, days_trained: int) -> None:
        self.settings = settings
        self.mask = legal_mask(settings.params)
        self.q, self.visits, self.env = q, visits, env
        self.agent_rng, self.state, self.days_trained = agent_rng, state, days_trained

    @classmethod
    def new(cls, settings: Settings) -> Trainer:
        """Day 0, set up exactly as ``run_q_learning`` sets itself up."""
        params = settings.params
        env_seed, agent_seed = np.random.SeedSequence(settings.seed).spawn(2)
        agent_rng = np.random.default_rng(agent_seed)
        env = InventoryEnv(params)
        mask = legal_mask(params)
        q = np.zeros(mask.shape)
        q[~mask] = -np.inf
        visits = np.zeros(mask.shape)
        state, _ = env.reset(seed=env_seed)
        return cls(settings, q, visits, env, agent_rng, state, 0)

    def train(self, days: int) -> None:
        """Play ``days`` more days, with the loop body of ``run_q_learning``."""
        s = self.settings
        for _ in range(days):
            action = int(epsilon_greedy(self.q, self.state, s.epsilon, self.mask, self.agent_rng))
            next_state, reward, terminated, truncated, _ = self.env.step(action)
            step = s.alpha / (1.0 + self.visits[self.state, action] / s.half_life)
            self.visits[self.state, action] += 1
            q_update(self.q, self.state, action, reward, next_state, step, GAMMA, self.mask)
            self.state = next_state
            if terminated or truncated:
                self.state, _ = self.env.reset()  # seed=None keeps the demand stream going
            self.days_trained += 1

    def greedy(self):
        """The greedy policy of the table (ties go to the smaller order)."""
        return greedy_policy(self.q, self.mask, "Q-learning")
