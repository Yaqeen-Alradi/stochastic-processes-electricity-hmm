import numpy as np


def backward(obs, P, E):
    """
    Backward algorithm.
    obs: sequence of observation indices (0=Low, 1=Medium, 2=High)
    P:   (N x N) transition matrix
    E:   (N x M) emission matrix
    returns beta: (T x N), where beta[t, i] = P(o_{t+1..T} | state_t = i)
    """
    obs = np.asarray(obs)
    T, N = len(obs), P.shape[0]
    beta = np.ones((T, N))                      # beta_T(i) = 1
    for t in range(T - 2, -1, -1):
        beta[t] = P @ (E[:, obs[t + 1]] * beta[t + 1])
    return beta


def backward_likelihood(obs, pi, E, beta):
    """P(O | model) = sum_i pi_i * E_i(o_1) * beta_1(i)"""
    obs = np.asarray(obs)
    return float(np.sum(pi * E[:, obs[0]] * beta[0]))
