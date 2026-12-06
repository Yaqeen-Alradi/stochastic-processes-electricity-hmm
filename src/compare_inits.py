
"""
 Baum-Welch from several different initializations.

"""
import json
from pathlib import Path

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from train import baum_welch, load_observations, load_initial_params

BASE_DIR = Path(__file__).resolve().parent.parent
OUT_JSON = BASE_DIR / "docs" / "init_comparison.json"
OUT_PLOT = BASE_DIR / "docs" / "loglik_comparison.png"

SYMBOLS = ["Low", "Medium", "High"]
N, M = 3, 3


def random_init(seed):
    """Random row-stochastic P, E and pi (Dirichlet), reproducible by seed."""
    rng = np.random.default_rng(seed)
    return (rng.dirichlet(np.ones(N), size=N),
            rng.dirichlet(np.ones(M), size=N),
            rng.dirichlet(np.ones(N)))


def near_uniform_init(seed=0):
    """Almost uniform start. Exactly uniform rows would never break symmetry,
    so a tiny perturbation is added."""
    rng = np.random.default_rng(seed)

    def norm(x):
        return x / x.sum(axis=-1, keepdims=True)

    return (norm(np.ones((N, N)) + 0.05 * rng.random((N, N))),
            norm(np.ones((N, M)) + 0.05 * rng.random((N, M))),
            norm(np.ones(N) + 0.05 * rng.random(N)))


def align(P, E, pi):
    """Sort hidden states by expected emitted symbol (Low -> High).
    Baum-Welch can return the same model with the states in a different order
    (label switching), so we reorder before comparing."""
    order = np.argsort(E @ np.arange(M))
    return P[np.ix_(order, order)], E[order], pi[order]


if __name__ == "__main__":
    obs = load_observations()
    P0, E0, pi0 = load_initial_params()

    inits = {
        "A: data-driven (R3)": (P0, E0, pi0),
        "B: near-uniform": near_uniform_init(),
        "C: random seed 1": random_init(1),
        "D: random seed 2": random_init(2),
    }

    results = {}
    for name, (P, E, pi) in inits.items():
        assert np.allclose(P.sum(1), 1) and np.allclose(E.sum(1), 1) \
               and np.isclose(pi.sum(), 1)
        Pf, Ef, pif, ll, conv = baum_welch(obs, P, E, pi, verbose=False)
        Pa, Ea, pia = align(Pf, Ef, pif)
        results[name] = dict(P=Pa, E=Ea, pi=pia, ll=ll, converged=conv)

    ref = next(iter(results.values()))
    print(f"{'Initialization':24s} {'iters':>5s} {'final log-lik':>14s} "
          f"{'conv':>5s} {'max|dP|':>8s} {'max|dE|':>8s}")
    for name, r in results.items():
        dP = np.abs(r["P"] - ref["P"]).max()
        dE = np.abs(r["E"] - ref["E"]).max()
        print(f"{name:24s} {len(r['ll']):5d} {r['ll'][-1]:14.4f} "
              f"{str(r['converged']):>5s} {dP:8.4f} {dE:8.4f}")
        r["max_dP_vs_A"], r["max_dE_vs_A"] = float(dP), float(dE)

    best = max(results, key=lambda k: results[k]["ll"][-1])
    spread = (max(r["ll"][-1] for r in results.values())
              - min(r["ll"][-1] for r in results.values()))
    print(f"\nBest log-likelihood: {best}")
    print(f"Spread between runs: {spread:.4f}")
    print("-> same maximum reached" if spread < 0.1 else
          "-> different local maxima: keep the best run")

    np.set_printoptions(precision=4, suppress=True)
    for name, r in results.items():
        print(f"\n{name}\nE (states ordered Low->High):\n{r['E']}\nP:\n{r['P']}"
              f"\npi: {r['pi']}")

    # ---- plot: full curves + zoom after the first iterations ----
    fig, ax = plt.subplots(1, 2, figsize=(12, 4))
    for name, r in results.items():
        x = np.arange(1, len(r["ll"]) + 1)
        ax[0].plot(x, r["ll"], marker="o", markersize=3, label=name)
        ax[1].plot(x[3:], r["ll"][3:], marker="o", markersize=3, label=name)
    ax[0].set_title("Log-likelihood vs iteration (all initializations)")
    ax[1].set_title("Zoom: from iteration 4")
    for a in ax:
        a.set_xlabel("Iteration");
        a.set_ylabel("Log-likelihood");
        a.grid(True)
    ax[0].legend()
    fig.savefig(OUT_PLOT, dpi=150, bbox_inches="tight")
    plt.close(fig)

    with open(OUT_JSON, "w") as f:
        json.dump({k: {"P": v["P"].tolist(), "E": v["E"].tolist(),
                       "pi": v["pi"].tolist(), "log_likelihoods": v["ll"],
                       "iterations": len(v["ll"]), "converged": v["converged"],
                       "max_dP_vs_A": v["max_dP_vs_A"],
                       "max_dE_vs_A": v["max_dE_vs_A"]}
                   for k, v in results.items()}, f, indent=2)
    print(f"\nSaved: {OUT_JSON}\nSaved: {OUT_PLOT}")