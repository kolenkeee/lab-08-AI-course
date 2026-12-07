"""The three learner functions pass the supplied checks and keep their basic contracts."""

import numpy as np

from lab08_core import ShopParams, check_bellman_backup, check_q_learning, legal_mask
from shoplearn.learners import bellman_backup, epsilon_greedy, q_update


def test_bellman_backup_passes_supplied_check():
    check_bellman_backup(bellman_backup)


def test_q_learning_functions_pass_supplied_check():
    check_q_learning(epsilon_greedy, q_update)


def test_backup_marks_illegal_orders_minus_inf():
    from lab08_core import transition_model
    params = ShopParams()
    p_next, reward = transition_model(params)
    mask = legal_mask(params)
    q = bellman_backup(p_next, reward, mask, np.zeros(params.n_states), 0.95)
    assert np.all(np.isneginf(q[~mask]))


def test_epsilon_greedy_never_picks_an_illegal_order():
    params = ShopParams()
    mask = legal_mask(params)
    q = np.zeros(mask.shape)
    rng = np.random.default_rng(1)
    for state in range(params.n_states):
        for _ in range(50):
            assert mask[state, epsilon_greedy(q, state, 1.0, mask, rng)]
