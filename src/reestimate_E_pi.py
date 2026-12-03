import numpy as np


def reestimate_pi(gamma):
    """
    Baum-Welch re-estimation of the initial distribution (Member 8).

    pi_new[i] = gamma[0, i]

    gamma : (T, N)  state posteriors, gamma[t, i] = P(state_t = i | O, model)
    Returns pi_new : (N,)
    """
    gamma = np.asarray(gamma, dtype=float)
    pi_new = gamma[0].copy()
    return pi_new / pi_new.sum()


def reestimate_E(gamma, obs, M=3, eps=1e-12):
    """
    Baum-Welch re-estimation of the emission matrix (Member 8).

    E_new[j, k] = sum_{t : obs[t] == k} gamma[t, j]  /  sum_t gamma[t, j]

    gamma : (T, N)  state posteriors
    obs   : (T,)    observations coded as ints (0=Low, 1=Medium, 2=High)
    M     : number of observation symbols
    eps   : tiny floor so no probability becomes exactly 0

    Returns E_new : (N, M), every row sums to 1
    """
    gamma = np.asarray(gamma, dtype=float)
    obs = np.asarray(obs, dtype=int)
    T, N = gamma.shape
    if len(obs) != T:
        raise ValueError("obs and gamma must have the same length T")

    E_new = np.zeros((N, M))
    for k in range(M):
        E_new[:, k] = gamma[obs == k].sum(axis=0)   # numerator for symbol k

    E_new += eps                                     # avoid zeros
    E_new /= E_new.sum(axis=1, keepdims=True)        # divide by sum_t gamma[t, j]
    return E_new


def reestimate_E_pi(gamma, obs, M=3):
    """Convenience wrapper: returns (E_new, pi_new)."""
    return reestimate_E(gamma, obs, M), reestimate_pi(gamma)
