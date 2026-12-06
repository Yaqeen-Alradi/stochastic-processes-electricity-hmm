import sys, os
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from forward import forward, sequence_likelihood

P = np.array([[0.9, 0.05, 0.05], [0.05, 0.9, 0.05], [0.05, 0.05, 0.9]])
E = np.array([[0.9, 0.05, 0.05], [0.05, 0.9, 0.05], [0.05, 0.05, 0.9]])
pi = np.array([1 / 3, 1 / 3, 1 / 3])


def test_matches_forward():
    obs = [0, 0, 1, 2, 2]
    loglik, lik = sequence_likelihood(P, E, pi, obs)
    _, _, ll = forward(P, E, pi, obs)
    assert np.isclose(loglik, ll) and np.isclose(lik, np.exp(ll))


def test_structured_beats_random():
    rng = np.random.default_rng(0)
    structured = np.repeat(rng.integers(0, 3, size=50), 20)   # long runs
    shuffled = rng.permutation(structured)
    ll_structured, _ = sequence_likelihood(P, E, pi, structured)
    ll_shuffled, _ = sequence_likelihood(P, E, pi, shuffled)
    assert ll_structured > ll_shuffled


if __name__ == "__main__":
    test_matches_forward()
    test_structured_beats_random()
    print("OK")
