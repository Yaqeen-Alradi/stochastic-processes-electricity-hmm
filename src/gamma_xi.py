import numpy as np


def compute_gamma(alpha, beta):
    """
    Compute gamma (state posterior probabilities).

    Parameters
    ----------
    alpha : ndarray, shape (T, N)  -- forward probabilities
    beta  : ndarray, shape (T, N)  -- backward probabilities

    Returns
    -------
    gamma : ndarray, shape (T, N)
        gamma[t, i] = P(state_t = i | O, lambda)
    """
    alpha = np.asarray(alpha, dtype=float)
    beta = np.asarray(beta, dtype=float)

    if alpha.shape != beta.shape:
        raise ValueError("alpha and beta must have the same shape")

    numerator = alpha * beta                      # (T, N)
    denominator = numerator.sum(axis=1, keepdims=True)  # (T, 1)  = P(O|lambda)
    gamma = numerator / denominator
    return gamma


def verify_gamma(gamma, tol=1e-8):
    """
    Check that every row of gamma sums to 1 and all values are in [0, 1].
    Returns True/False and prints a report.
    """
    row_sums = gamma.sum(axis=1)
    sums_ok = np.allclose(row_sums, 1.0, atol=tol)
    range_ok = bool(np.all(gamma >= -tol) and np.all(gamma <= 1 + tol))

    print("Rows sum to 1:      ", sums_ok)
    print("Values within [0,1]:", range_ok)
    print("Max |row_sum - 1|:  ", np.max(np.abs(row_sums - 1.0)))
    return sums_ok and range_ok