"""Baum-Welch re-estimation of the transition matrix P (Project 2, R4 - Re-estimation 1).

    a_ij_new = sum_t xi_t(i, j) / sum_t gamma_t(i),   t = 1 .. T-1
"""
import numpy as np


def reestimate_P(xis, gammas, eps=1e-12):
    """
    Parameters
    ----------
    xis    : list of arrays, each (T_k - 1, N, N)  -> xi_t(i, j) for sequence k
    gammas : list of arrays, each (T_k, N)         -> gamma_t(i) for sequence k
             (a single array is also accepted for one sequence)
    eps    : guards against division by zero for states never visited

    Returns
    -------
    P_new : (N, N) array, every row sums to 1
    """
    if isinstance(xis, np.ndarray) and xis.ndim == 3:
        xis, gammas = [xis], [gammas]

    N = gammas[0].shape[1]
    numerator = np.zeros((N, N))
    denominator = np.zeros(N)

    for xi, gamma in zip(xis, gammas):
        if xi.shape[0] != gamma.shape[0] - 1:
            raise ValueError("xi must have T-1 time steps and gamma T time steps")
        numerator += xi.sum(axis=0)             # sum_{t=1}^{T-1} xi_t(i, j)
        denominator += gamma[:-1].sum(axis=0)   # sum_{t=1}^{T-1} gamma_t(i)

    P_new = numerator / np.maximum(denominator, eps)[:, None]

    # لو حالة ما اتزارتش خالص، صفها بيبقى أصفار -> نديها توزيع متساوي
    row_sums = P_new.sum(axis=1, keepdims=True)
    empty = (row_sums == 0).ravel()
    P_new[empty] = 1.0 / N
    row_sums[empty] = 1.0

    P_new /= row_sums                            # numerical safety
    return P_new
