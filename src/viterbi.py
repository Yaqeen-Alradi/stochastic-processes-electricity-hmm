
import numpy as np


def viterbi(P, E, pi, obs):
    """
    Viterbi decoding in log-space (no underflow on long sequences).

    Returns
    -------
    path    : (T,) most likely hidden-state sequence
    logprob : float, log P(best path, obs | model)
    """
    P, E, pi = np.asarray(P, float), np.asarray(E, float), np.asarray(pi, float)
    obs = np.asarray(obs, dtype=int)
    T, N = len(obs), P.shape[0]
    with np.errstate(divide="ignore"):  # log(0) = -inf is fine here
        logP, logE, logpi = np.log(P), np.log(E), np.log(pi)

    delta = np.zeros((T, N))
    psi = np.zeros((T, N), dtype=int)
    delta[0] = logpi + logE[:, obs[0]]
    for t in range(1, T):
        scores = delta[t - 1][:, None] + logP  # (from, to)
        psi[t] = scores.argmax(axis=0)
        delta[t] = scores.max(axis=0) + logE[:, obs[t]]

    path = np.zeros(T, dtype=int)
    path[-1] = delta[-1].argmax()
    for t in range(T - 2, -1, -1):
        path[t] = psi[t + 1, path[t + 1]]
    return path, float(delta[-1].max())