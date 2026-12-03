import numpy as np


def compute_xi(alpha, beta, P, E, obs, c):
    """
    Compute transition posteriors xi[t, i, j] = P(s_t=i, s_{t+1}=j | O, model)
    from scaled alpha, beta, and scaling factors c.
    Returns an array of shape (T - 1, N, N).
    """
    
    alpha = np.asarray(alpha, dtype=float)
    beta = np.asarray(beta, dtype=float)
    P = np.asarray(P, dtype=float)
    E = np.asarray(E, dtype=float)
    obs = np.asarray(obs, dtype=int)
    c = np.asarray(c, dtype=float)

    T, N = alpha.shape
    if beta.shape != (T, N):
        raise ValueError("alpha and beta must have the same shape")
    if len(obs) != T or len(c) != T:
        raise ValueError("obs and c must have length T")
    if T < 2:
        raise ValueError("xi needs at least 2 observations")

    # b[t, j] = E[j, obs[t+1]] * beta[t+1, j]      -> shape (T-1, N)
    b = E[:, obs[1:]].T * beta[1:]

    # xi[t, i, j] = alpha[t, i] * P[i, j] * b[t, j] / c[t+1]
    xi = alpha[:-1, :, None] * P[None, :, :] * b[:, None, :]
    xi /= c[1:, None, None]
    return xi


def verify_xi(xi, gamma, tol=1e-8):
    """
    Check xi against gamma:
      1. sum over j of xi[t, i, j] must equal gamma[t, i]   (t = 0 .. T-2)
      2. sum over i, j of xi[t] must equal 1 for every t
      3. all values must lie in [0, 1]
    Returns True/False and prints a report.
    """
    marginal_ok = np.allclose(xi.sum(axis=2), gamma[:-1], atol=tol)
    total = xi.sum(axis=(1, 2))
    total_ok = np.allclose(total, 1.0, atol=tol)
    range_ok = bool(np.all(xi >= -tol) and np.all(xi <= 1 + tol))

    print("sum_j xi[t,i,j] == gamma[t,i]:", marginal_ok)
    print("Each xi[t] sums to 1:         ", total_ok)
    print("Values within [0,1]:          ", range_ok)
    print("Max |sum_j xi - gamma|:       ", np.max(np.abs(xi.sum(axis=2) - gamma[:-1])))
    print("Max |total - 1|:              ", np.max(np.abs(total - 1.0)))
    return marginal_ok and total_ok and range_ok