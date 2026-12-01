import sys, os, itertools
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from backward import backward, backward_likelihood


def brute_force_likelihood(obs, pi, P, E):
    N, total = len(pi), 0.0
    for states in itertools.product(range(N), repeat=len(obs)):
        p = pi[states[0]] * E[states[0], obs[0]]
        for t in range(1, len(obs)):
            p *= P[states[t - 1], states[t]] * E[states[t], obs[t]]
        total += p
    return total


def test_backward_matches_brute_force():
    pi = np.array([0.5, 0.3, 0.2])
    P = np.array([[0.7, 0.2, 0.1], [0.2, 0.6, 0.2], [0.1, 0.3, 0.6]])
    E = np.array([[0.6, 0.3, 0.1], [0.2, 0.5, 0.3], [0.1, 0.3, 0.6]])
    obs = [0, 2, 1, 1, 0]

    beta = backward(obs, P, E)
    p_bwd = backward_likelihood(obs, pi, E, beta)
    p_brute = brute_force_likelihood(obs, pi, P, E)
    assert np.isclose(p_bwd, p_brute)
