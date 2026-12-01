import numpy as np


def forward(P, E, pi, obs):
    """
    Scaled Forward algorithm.

    P   : (N, N) transition matrix
    E   : (N, M) emission matrix, E[i, k] = P(obs = k | state = i)
    pi  : (N,)   initial state distribution
    obs : (T,)   observations coded as ints (0=Low, 1=Medium, 2=High)

    Returns
    -------
    alpha  : (T, N) scaled forward variables
    c      : (T,)   scaling factors
    loglik : float  log P(obs | model)
    """
    P, E, pi = np.asarray(P), np.asarray(E), np.asarray(pi)
    obs = np.asarray(obs, dtype=int)
    T, N = len(obs), P.shape[0]

    alpha = np.zeros((T, N))
    c = np.zeros(T)

    alpha[0] = pi * E[:, obs[0]]
    c[0] = alpha[0].sum()
    alpha[0] /= c[0]

    for t in range(1, T):
        alpha[t] = (alpha[t - 1] @ P) * E[:, obs[t]]
        c[t] = alpha[t].sum()
        alpha[t] /= c[t]

    loglik = float(np.sum(np.log(c)))
    return alpha, c, loglik


def sequence_likelihood(P, E, pi, new_obs):
    """R8: likelihood of a new observation sequence under the trained model."""
    _, _, loglik = forward(P, E, pi, new_obs)
    return loglik, float(np.exp(loglik))