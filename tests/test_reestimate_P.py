import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))

import numpy as np
from forward import forward
from backward import backward
from gamma import compute_gamma
from xi import compute_xi
from reestimate_P import reestimate_P


def toy_model():
    pi = np.array([0.5, 0.3, 0.2])
    P = np.array([[0.7, 0.2, 0.1], [0.3, 0.5, 0.2], [0.2, 0.3, 0.5]])
    E = np.array([[0.7, 0.2, 0.1], [0.2, 0.6, 0.2], [0.1, 0.2, 0.7]])
    return P, E, pi


def run_pipeline(P, E, pi, obs):
    """Real team pipeline: forward -> backward -> gamma -> xi."""
    alpha, c, _ = forward(P, E, pi, obs)
    beta = backward(P, E, obs, c)
    gamma = compute_gamma(alpha, beta)
    xi = compute_xi(alpha, beta, P, E, obs, c)
    return gamma, xi


def make_sequences():
    rng = np.random.default_rng(0)
    return [rng.integers(0, 3, size=50) for _ in range(3)]


def test_rows_sum_to_one_and_valid_range():
    P, E, pi = toy_model()
    results = [run_pipeline(P, E, pi, obs) for obs in make_sequences()]
    P_new = reestimate_P([xi for _, xi in results], [g for g, _ in results])
    assert np.allclose(P_new.sum(axis=1), 1.0)
    assert np.all((P_new >= 0) & (P_new <= 1))


def test_xi_gamma_consistency():
    P, E, pi = toy_model()
    gamma, xi = run_pipeline(P, E, pi, make_sequences()[0])
    assert np.allclose(xi.sum(axis=2), gamma[:-1])


def test_single_sequence_input():
    P, E, pi = toy_model()
    gamma, xi = run_pipeline(P, E, pi, make_sequences()[0])
    assert np.allclose(reestimate_P(xi, gamma), reestimate_P([xi], [gamma]))


if __name__ == "__main__":
    test_rows_sum_to_one_and_valid_range()
    test_xi_gamma_consistency()
    test_single_sequence_input()
    print("All reestimate_P tests passed")
