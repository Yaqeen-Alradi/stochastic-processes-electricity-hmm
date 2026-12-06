import sys, os, itertools
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from viterbi import viterbi

P = np.array([[0.7, 0.2, 0.1], [0.2, 0.6, 0.2], [0.1, 0.3, 0.6]])
E = np.array([[0.7, 0.2, 0.1], [0.2, 0.6, 0.2], [0.1, 0.2, 0.7]])
pi = np.array([0.4, 0.3, 0.3])


def brute_force_best(obs):
    best, best_p = None, -1.0
    for s in itertools.product(range(3), repeat=len(obs)):
        p = pi[s[0]] * E[s[0], obs[0]]
        for t in range(1, len(obs)):
            p *= P[s[t - 1], s[t]] * E[s[t], obs[t]]
        if p > best_p:
            best, best_p = s, p
    return np.array(best), best_p


def test_matches_brute_force():
    obs = [0, 1, 2, 2, 1, 0, 0]
    path, logp = viterbi(P, E, pi, obs)
    best, best_p = brute_force_best(obs)
    assert np.array_equal(path, best)
    assert np.isclose(np.exp(logp), best_p)


def test_long_sequence_no_underflow():
    obs = np.random.default_rng(0).integers(0, 3, 5000)
    path, logp = viterbi(P, E, pi, obs)
    assert len(path) == 5000 and np.isfinite(logp)