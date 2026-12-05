
import json
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")  # save the figure to a file (no popup window needed)
import matplotlib.pyplot as plt

# Teammates' functions
from forward import forward  # Member 3
from backward import backward  # Member 4
from gamma import compute_gamma  # Member 5
from xi import compute_xi  # Member 6
from reestimate_P import reestimate_P  # Member 7
from reestimate_E_pi import reestimate_E, reestimate_pi  # Member 8

BASE_DIR = Path(__file__).resolve().parent.parent
OBS_FILE = BASE_DIR / "data" / "processed" / "electricity_observations.csv"
INIT_FILE = BASE_DIR / "docs" / "initial_params.json"
PLOT_FILE = BASE_DIR / "docs" / "loglik_plot.png"
RESULT_FILE = BASE_DIR / "docs" / "trained_params.json"

# ---------------------------------------------------------------
# Stopping criterion (report this in the documentation)
#   Stop when the improvement of the log-likelihood between two
#   consecutive iterations is smaller than TOL, or when MAX_ITER
#   iterations have been reached.
# ---------------------------------------------------------------
TOL = 1e-3
MAX_ITER = 500


def baum_welch(obs, P, E, pi, max_iter=MAX_ITER, tol=TOL, verbose=True):
    """
    Baum-Welch training loop.

    obs : (T,) observations coded as ints (0=Low, 1=Medium, 2=High)
    P, E, pi : initial parameters

    Returns P, E, pi, log_likelihoods, converged (bool)
    """
    P, E, pi = np.array(P, float), np.array(E, float), np.array(pi, float)
    M = E.shape[1]
    log_likelihoods = []
    converged = False

    for it in range(1, max_iter + 1):
        # ---------------- E-step ----------------
        alpha, c, loglik = forward(P, E, pi, obs)
        beta = backward(P, E, obs, c)
        gamma = compute_gamma(alpha, beta)
        xi = compute_xi(alpha, beta, P, E, obs, c)

        log_likelihoods.append(loglik)
        if verbose and (it == 1 or it % 10 == 0):
            print(f"Iteration {it:4d} | log-likelihood = {loglik:.4f}")

        # ---------------- convergence check ----------------
        # (done before the M-step so the last logged value belongs
        #  to the parameters we return)
        if it > 1:
            improvement = loglik - log_likelihoods[-2]
            if improvement < -1e-6:
                print(f"WARNING: log-likelihood decreased by {-improvement:.6f} "
                      f"at iteration {it} (possible bug)")
            if abs(improvement) < tol:
                converged = True
                if verbose:
                    print(f"\nConverged at iteration {it} "
                          f"(improvement {improvement:.2e} < tol {tol:g})")
                break

        # ---------------- M-step ----------------
        P = reestimate_P(xi, gamma)
        E = reestimate_E(gamma, obs, M)
        pi = reestimate_pi(gamma)

    if not converged and verbose:
        print(f"\nReached max_iter = {max_iter} without meeting tol = {tol:g}")

    return P, E, pi, log_likelihoods, converged


def plot_loglik(log_likelihoods, path=PLOT_FILE, title="Baum-Welch Convergence"):
    """Plot log-likelihood versus iteration number and save it."""
    plt.figure(figsize=(7, 4))
    plt.plot(range(1, len(log_likelihoods) + 1), log_likelihoods,
             marker="o", markersize=3)
    plt.xlabel("Iteration")
    plt.ylabel("Log-likelihood")
    plt.title(title)
    plt.grid(True)
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Plot saved to: {path}")


def load_observations():
    df = pd.read_csv(OBS_FILE)
    return df["observation"].to_numpy(dtype=int)


def load_initial_params():
    with open(INIT_FILE) as f:
        p = json.load(f)
    return np.array(p["P"]), np.array(p["E"]), np.array(p["pi"])


if __name__ == "__main__":
    obs = load_observations()
    P0, E0, pi0 = load_initial_params()
    print(f"Loaded {len(obs):,} observations\n")

    P, E, pi, ll, converged = baum_welch(obs, P0, E0, pi0)

    np.set_printoptions(precision=4, suppress=True)
    print("\nFinal pi:", pi)
    print("\nFinal P:\n", P)
    print("\nFinal E:\n", E)
    print(f"\nFinal log-likelihood: {ll[-1]:.4f}")
    print(f"Iterations: {len(ll)} | converged: {converged}")

    # sanity checks (rows must sum to 1, log-likelihood must not decrease)
    assert np.allclose(P.sum(axis=1), 1) and np.allclose(E.sum(axis=1), 1)
    assert np.isclose(pi.sum(), 1)
    assert np.all(np.diff(ll) > -1e-6), "log-likelihood decreased!"

    plot_loglik(ll)

    with open(RESULT_FILE, "w") as f:
        json.dump({"pi": pi.tolist(), "P": P.tolist(), "E": E.tolist(),
                   "log_likelihoods": ll, "converged": converged,
                   "tol": TOL, "max_iter": MAX_ITER}, f, indent=2)
    print(f"Results saved to: {RESULT_FILE}")