import numpy as np
from src.reestimate_P import reestimate_P


def _forward_backward(pi, P, E, obs):
    """Tiny reference implementation, only used to build test inputs."""
    T, N = len(obs), len(pi)
    alpha = np.zeros((T, N)); beta = np.ones((T, N))
    alpha[0] = pi * E[:, obs[0]]
    for t in range(1, T):
        alpha[t] = (alpha[t - 1] @ P) * E[:, obs[t]]
    for t in range(T - 2, -1, -1):
        beta[t] = P @ (E[:, obs[t + 1]] * beta[t + 1])
    like = alpha[-1].sum()
    gamma = alpha * beta / like
    xi = np.zeros((T - 1, N, N))
    for t in range(T - 1):
        xi[t] = alpha[t][:, None] * P * (E[:, obs[t + 1]] * beta[t + 1])[None, :] / like
    return gamma, xi


def _toy():
    pi = np.array([0.5, 0.3, 0.2])
    P = np.array([[0.7, 0.2, 0.1], [0.3, 0.5, 0.2], [0.2, 0.3, 0.5]])
    E = np.array([[0.7, 0.2, 0.1], [0.2, 0.6, 0.2], [0.1, 0.2, 0.7]])
    rng = np.random.default_rng(0)
    seqs = [rng.integers(0, 3, size=50) for _ in range(3)]
    return pi, P, E, seqs


def test_rows_sum_to_one_and_valid_range():
    pi, P, E, seqs = _toy()
    gx = [_forward_backward(pi, P, E, o) for o in seqs]
    P_new = reestimate_P([x for _, x in gx], [g for g, _ in gx])
    assert np.allclose(P_new.sum(axis=1), 1.0)
    assert np.all((P_new >= 0) & (P_new <= 1))


def test_xi_gamma_consistency():
    pi, P, E, seqs = _toy()
    gamma, xi = _forward_backward(pi, P, E, seqs[0])
    assert np.allclose(xi.sum(axis=2), gamma[:-1])


def test_single_sequence_input():
    pi, P, E, seqs = _toy()
    gamma, xi = _forward_backward(pi, P, E, seqs[0])
    assert np.allclose(reestimate_P(xi, gamma), reestimate_P([xi], [gamma]))
