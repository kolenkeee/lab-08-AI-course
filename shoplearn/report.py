"""What evaluate and compare print: plain dicts that become one JSON object."""

from __future__ import annotations

from typing import Any

import numpy as np

from lab08_core import ShopParams, compare_strategies, run_value_iteration, score_policy
from shoplearn import GAMMA
from shoplearn.checkpoint import q_sha256
from shoplearn.learners import bellman_backup, epsilon_greedy, q_update
from shoplearn.training import Trainer


def _json_float(x: float) -> float | str:
    """JSON has no infinity: write it as the string "inf"."""
    return "inf" if x == float("inf") else x


def evaluate(trainer: Trainer) -> dict[str, Any]:
    """How good the greedy policy of the saved table is, against value iteration's optimum."""
    s = trainer.settings
    policy = trainer.greedy()
    score = score_policy(s.params, policy, GAMMA)
    optimum = run_value_iteration(s.params, GAMMA, bellman_backup).score
    return {
        "days_trained": trainer.days_trained,
        "fee": s.fee,
        "seed": s.seed,
        "alpha": s.alpha,
        "half_life": _json_float(s.half_life),
        "epsilon": s.epsilon,
        "score": score,
        "optimum": optimum,
        "regret": optimum - score,
        "policy": [int(a) for a in np.argmax(policy.probs, axis=1)],
        "q_sha256": q_sha256(trainer.q),
    }


def compare(fee: int, days: int, n_seeds: int) -> dict[str, Any]:
    """The three routes of Lab 07 on one shop: Q-learning gets ``days`` days, seeds 0..n_seeds-1."""
    result = compare_strategies(ShopParams(order_fixed_cost=fee), GAMMA, backup=bellman_backup,
                                choose_action=epsilon_greedy, update=q_update, q_steps=days,
                                seeds=tuple(range(n_seeds)))
    return {"fee": fee, "days": days, "n_seeds": n_seeds, "optimum": result.optimum,
            "routes": result.rows()}
