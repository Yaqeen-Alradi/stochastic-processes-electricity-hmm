import os, sys
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))

from forward import forward
from backward import backward
from gamma import compute_gamma
from reestimate_E_pi import reestimate_E, reestimate_pi, reestimate_E_pi


def toy():
    pi = np.array([0.5, 0.3, 0.2])
    P = np.array([[0.7, 0.2, 0.1], [0.2, 0.6, 0.2], [0.1, 0.3, 0.6]])
    E = np.array([[0.6, 0.3, 0.1], [0.2, 0.5, 0.3], [0.1, 0.3, 0.6]])
    obs = np.array([0, 2, 1, 1, 0, 2, 2, 1, 0, 0, 1, 2])
    return P, E, pi, obs


def get_gamma(P, E, pi, obs):
    alpha, c, ll = forward(P, E, pi, obs)
    beta = backward(P, E, obs, c)
    return compute_gamma(alpha, beta)


def test_rows_sum_to_one():
    P, E, pi, obs = toy()
    g = get_gamma(P, E, pi, obs)
    E_new, pi_new = reestimate_E_pi(g, obs)
    assert E_new.shape == (3, 3)
    assert np.allclose(E_new.sum(axis=1), 1.0)
    assert np.isclose(pi_new.sum(), 1.0)
    assert np.all(E_new > 0) and np.all(pi_new >= 0)


def test_pi_equals_gamma0():
    P, E, pi, obs = toy()
    g = get_gamma(P, E, pi, obs)
    assert np.allclose(reestimate_pi(g), g[0])


def test_E_matches_manual_loop():
    P, E, pi, obs = toy()
    g = get_gamma(P, E, pi, obs)
    E_new = reestimate_E(g, obs)
    for j in range(3):
        for k in range(3):
            num = sum(g[t, j] for t in range(len(obs)) if obs[t] == k)
            den = g[:, j].sum()
            assert np.isclose(E_new[j, k], num / den)


def test_hard_assignment():
    # if gamma is 100% sure, E is just symbol frequencies per state
    obs = np.array([0, 0, 1, 2, 2, 2])
    g = np.array([[1, 0], [1, 0], [1, 0], [0, 1], [0, 1], [0, 1]], dtype=float)
    E_new = reestimate_E(g, obs, M=3)
    assert np.allclose(E_new, [[2/3, 1/3, 0], [0, 0, 1]], atol=1e-9)
