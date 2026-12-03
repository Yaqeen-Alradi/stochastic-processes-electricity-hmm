import os, sys, json, itertools
import numpy as np
import pandas as pd
import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(HERE, "..")
sys.path.insert(0, os.path.join(ROOT, "src"))

from forward import forward
from backward import backward
from gamma import compute_gamma
from xi import compute_xi, verify_xi


def toy_model():
    pi = np.array([0.5, 0.3, 0.2])
    P = np.array([[0.7, 0.2, 0.1], [0.2, 0.6, 0.2], [0.1, 0.3, 0.6]])
    E = np.array([[0.6, 0.3, 0.1], [0.2, 0.5, 0.3], [0.1, 0.3, 0.6]])
    return P, E, pi


def brute_force_xi(P, E, pi, obs):
    """xi[t,i,j] by enumerating every hidden path (only for tiny T)."""
    N, T = len(pi), len(obs)
    xi = np.zeros((T - 1, N, N))
    total = 0.0
    for s in itertools.product(range(N), repeat=T):
        p = pi[s[0]] * E[s[0], obs[0]]
        for t in range(1, T):
            p *= P[s[t - 1], s[t]] * E[s[t], obs[t]]
        total += p
        for t in range(T - 1):
            xi[t, s[t], s[t + 1]] += p
    return xi / total


def run_pipeline(P, E, pi, obs):
    alpha, c, _ = forward(P, E, pi, obs)
    beta = backward(P, E, obs, c)
    gamma = compute_gamma(alpha, beta)
    xi = compute_xi(alpha, beta, P, E, obs, c)
    return alpha, beta, c, gamma, xi


def test_matches_brute_force():
    P, E, pi = toy_model()
    obs = [0, 2, 1, 1, 0, 2]
    *_, xi = run_pipeline(P, E, pi, obs)
    assert np.allclose(xi, brute_force_xi(P, E, pi, obs))


def test_shape():
    P, E, pi = toy_model()
    obs = [0, 2, 1, 1, 0, 2, 2, 1]
    *_, xi = run_pipeline(P, E, pi, obs)
    assert xi.shape == (len(obs) - 1, 3, 3)


def test_xi_sums_to_one_each_t():
    P, E, pi = toy_model()
    obs = [0, 2, 1, 1, 0, 2, 2, 1, 0, 0]
    *_, xi = run_pipeline(P, E, pi, obs)
    assert np.allclose(xi.sum(axis=(1, 2)), 1.0)


def test_marginal_equals_gamma():
    P, E, pi = toy_model()
    obs = [0, 2, 1, 1, 0, 2, 2, 1, 0, 0]
    _, _, _, gamma, xi = run_pipeline(P, E, pi, obs)
    assert np.allclose(xi.sum(axis=2), gamma[:-1])
    assert verify_xi(xi, gamma)


def test_real_data():
    params = os.path.join(ROOT, "docs", "initial_params.json")
    data = os.path.join(ROOT, "data", "processed", "electricity_observations.csv")
    if not (os.path.exists(params) and os.path.exists(data)):
        pytest.skip("real data or initial_params.json not found")
    with open(params) as f:
        d = json.load(f)
    P, E, pi = np.array(d["P"]), np.array(d["E"]), np.array(d["pi"])
    obs = pd.read_csv(data)["observation"].to_numpy()

    _, _, _, gamma, xi = run_pipeline(P, E, pi, obs)
    print(f"\nT = {len(obs)}, xi shape = {xi.shape}")
    assert np.all(np.isfinite(xi))
    assert verify_xi(xi, gamma)


if __name__ == "__main__":
    pytest.main([__file__, "-v", "-s"])