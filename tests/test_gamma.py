import sys, os
sys.path.append(os.path.join(os.path.dirname(__file__), "..", "src"))

import numpy as np
from gamma_xi import compute_gamma, verify_gamma


def simple_forward_backward(pi, A, B, obs):
    """Tiny self-contained forward/backward just for testing gamma."""
    T, N = len(obs), len(pi)
    alpha = np.zeros((T, N))
    beta = np.zeros((T, N))

    alpha[0] = pi * B[:, obs[0]]
    for t in range(1, T):
        alpha[t] = (alpha[t - 1] @ A) * B[:, obs[t]]

    beta[T - 1] = 1.0
    for t in range(T - 2, -1, -1):
        beta[t] = A @ (B[:, obs[t + 1]] * beta[t + 1])

    return alpha, beta


def test_gamma_rows_sum_to_one():
    pi = np.array([0.5, 0.3, 0.2])
    A = np.array([[0.7, 0.2, 0.1],
                  [0.3, 0.5, 0.2],
                  [0.2, 0.3, 0.5]])
    B = np.array([[0.6, 0.3, 0.1],
                  [0.2, 0.5, 0.3],
                  [0.1, 0.3, 0.6]])
    obs = [0, 1, 2, 2, 1, 0, 0, 1]   # 0=Low, 1=Medium, 2=High

    alpha, beta = simple_forward_backward(pi, A, B, obs)
    gamma = compute_gamma(alpha, beta)

    assert verify_gamma(gamma)

    # P(O|lambda) must be the same at every t
    likelihoods = (alpha * beta).sum(axis=1)
    assert np.allclose(likelihoods, likelihoods[0])


if __name__ == "__main__":
    test_gamma_rows_sum_to_one()
    print("All gamma tests passed")