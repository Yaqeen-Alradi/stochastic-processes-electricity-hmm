import os, sys, json, itertools
import numpy as np
import pandas as pd
import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(HERE, "..")
sys.path.insert(0, os.path.join(ROOT, "src"))

from forward import forward
from backward import backward, backward_loglik


def toy_model():
    pi = np.array([0.5, 0.3, 0.2])
    P = np.array([[0.7, 0.2, 0.1], [0.2, 0.6, 0.2], [0.1, 0.3, 0.6]])
    E = np.array([[0.6, 0.3, 0.1], [0.2, 0.5, 0.3], [0.1, 0.3, 0.6]])
    return P, E, pi


def brute_force_loglik(P, E, pi, obs):
    N, total = len(pi), 0.0
    for states in itertools.product(range(N), repeat=len(obs)):
        p = pi[states[0]] * E[states[0], obs[0]]
        for t in range(1, len(obs)):
            p *= P[states[t - 1], states[t]] * E[states[t], obs[t]]
        total += p
    return float(np.log(total))


def test_matches_brute_force():
    P, E, pi = toy_model()
    obs = [0, 2, 1, 1, 0]
    _, c, _ = forward(P, E, pi, obs)
    beta = backward(P, E, obs, c)
    assert np.isclose(backward_loglik(P, E, pi, obs, beta, c),
                      brute_force_loglik(P, E, pi, obs))


def test_forward_equals_backward_loglik():
    P, E, pi = toy_model()
    obs = [0, 2, 1, 1, 0, 2, 2, 1, 0, 0]
    alpha, c, ll_fwd = forward(P, E, pi, obs)
    beta = backward(P, E, obs, c)
    ll_bwd = backward_loglik(P, E, pi, obs, beta, c)
    assert np.isclose(ll_fwd, ll_bwd)


def test_alpha_beta_sums_to_one():
    P, E, pi = toy_model()
    obs = [0, 2, 1, 1, 0, 2, 2, 1, 0, 0]
    alpha, c, _ = forward(P, E, pi, obs)
    beta = backward(P, E, obs, c)
    assert np.allclose((alpha * beta).sum(axis=1), 1.0)


def test_real_data_forward_vs_backward():
    params = os.path.join(ROOT, "docs", "initial_params.json")
    data = os.path.join(ROOT, "data", "processed", "electricity_observations.csv")
    if not (os.path.exists(params) and os.path.exists(data)):
        pytest.skip("real data or initial_params.json not found")
    with open(params) as f:
        d = json.load(f)
    P, E, pi = np.array(d["P"]), np.array(d["E"]), np.array(d["pi"])
    obs = pd.read_csv(data)["observation"].to_numpy()

    alpha, c, ll_fwd = forward(P, E, pi, obs)
    beta = backward(P, E, obs, c)
    ll_bwd = backward_loglik(P, E, pi, obs, beta, c)
    print(f"\nT = {len(obs)}")
    print(f"Forward  loglik = {ll_fwd:.10f}")
    print(f"Backward loglik = {ll_bwd:.10f}")
    print(f"Abs diff        = {abs(ll_fwd - ll_bwd):.3e}")
    assert np.isclose(ll_fwd, ll_bwd)
    assert np.allclose((alpha * beta).sum(axis=1), 1.0)
