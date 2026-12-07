"""The three functions from Lab 07: value iteration's backup and Q-learning's choice and update.

They keep the signatures the harness in ``lab08_core`` expects.
"""

import numpy as np


def bellman_backup(p_next: np.ndarray, reward: np.ndarray, mask: np.ndarray,
                   v: np.ndarray, gamma: float) -> np.ndarray:
    """Return q[s, a] = R[s, a] + gamma * sum over s2 of P[a, s, s2] * v[s2] (shape: states x actions).

    Orders that do not fit on the shelf get -inf, so they can never be the best order.
    """
    future = p_next @ v                   # future[a, s] = expected value of tomorrow, shape (actions, states)
    q = reward + gamma * future.T         # shape (states, actions)
    return np.where(mask, q, -np.inf)


def epsilon_greedy(q: np.ndarray, state: int, epsilon: float, mask: np.ndarray,
                   rng: np.random.Generator) -> int:
    """With probability epsilon a uniformly random legal order, otherwise the best legal order.

    Ties go to the smaller order (``argmax`` returns the first maximum).
    """
    legal = np.flatnonzero(mask[state])
    if rng.random() < epsilon:
        return int(rng.choice(legal))
    return int(legal[np.argmax(q[state, legal])])


def q_update(q: np.ndarray, state: int, action: int, reward: float, next_state: int,
             alpha: float, gamma: float, mask: np.ndarray) -> None:
    """One Q-learning step on q[state, action], in place.

    Moves q[state, action] a step alpha towards the target r + gamma * max over legal orders of Q(next).
    """
    best_next = np.max(q[next_state, mask[next_state]])
    target = reward + gamma * best_next
    q[state, action] += alpha * (target - q[state, action])
