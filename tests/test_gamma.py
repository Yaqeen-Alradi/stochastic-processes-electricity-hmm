import sys, os
sys.path.append(os.path.join(os.path.dirname(__file__), "..", "src"))

import itertools
import numpy as np
from gamma import compute_gamma, verify_gamma
from forward import forward
from backward import backward


def brute_force_gamma(P, E, pi, obs):
    """Enumerate every hidden path to get exact posteriors (small T only)."""
    T, N = len(obs), len(pi)
    gamma = np.zeros((T, N))
    total = 0.0
    for path in itertools.product(range(N), repeat=T):
        p = pi[path[0]] * E[path[0], obs[0]]
        for t in range(1, T):
            p *= P[path[t - 1], path[t]] * E[path[t], obs[t]]
        total += p
        for t in range(T):
            gamma[t, path[t]] += p
    return gamma / total


def make_model():
    pi = np.array([0.5, 0.3, 0.2])
    P = np.array([[0.7, 0.2, 0.1],
                  [0.3, 0.5, 0.2],
                  [0.2, 0.3, 0.5]])
    E = np.array([[0.6, 0.3, 0.1],
                  [0.2, 0.5, 0.3],
                  [0.1, 0.3, 0.6]])
    return P, E, pi


def test_gamma_rows_sum_to_one():
    P, E, pi = make_model()
    obs = [0, 1, 2, 2, 1, 0, 0, 1]
    alpha, c, _ = forward(P, E, pi, obs)
    beta = backward(P, E, obs, c)
    gamma = compute_gamma(alpha, beta)
    assert gamma.shape == (len(obs), 3)
    assert verify_gamma(gamma)


def test_gamma_matches_brute_force():
    P, E, pi = make_model()
    obs = [0, 2, 1, 1, 2, 0]          # T=6 -> 3^6 = 729 paths
    alpha, c, _ = forward(P, E, pi, obs)
    beta = backward(P, E, obs, c)
    gamma = compute_gamma(alpha, beta)
    expected = brute_force_gamma(P, E, pi, obs)
    assert np.allclose(gamma, expected, atol=1e-10)


if __name__ == "__main__":
    test_gamma_rows_sum_to_one()
    test_gamma_matches_brute_force()
    print("All gamma tests passed")