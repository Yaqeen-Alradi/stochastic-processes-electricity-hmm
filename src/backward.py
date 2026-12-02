import numpy as np


def backward(P, E, obs, c):
    """
    Scaled Backward algorithm (uses the scaling factors c from forward()).

    P   : (N, N) transition matrix
    E   : (N, M) emission matrix
    obs : (T,)   observations coded as ints (0=Low, 1=Medium, 2=High)
    c   : (T,)   scaling factors returned by forward()

    Returns
    -------
    beta : (T, N) scaled backward variables
           (alpha[t] * beta[t] sums to 1 for every t)
    """
    P, E = np.asarray(P), np.asarray(E)
    obs = np.asarray(obs, dtype=int)
    T, N = len(obs), P.shape[0]

    beta = np.ones((T, N))
    for t in range(T - 2, -1, -1):
        beta[t] = (P @ (E[:, obs[t + 1]] * beta[t + 1])) / c[t + 1]
    return beta


def backward_loglik(P, E, pi, obs, beta, c):
    """log P(obs | model) computed from the Backward variables."""
    pi, E = np.asarray(pi), np.asarray(E)
    obs = np.asarray(obs, dtype=int)
    first = np.sum(pi * E[:, obs[0]] * beta[0])
    return float(np.log(first) + np.sum(np.log(c[1:])))
