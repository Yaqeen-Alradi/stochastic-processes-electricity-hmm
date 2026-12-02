import sys, os, itertools
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from forward import forward, sequence_likelihood


def brute_force(P, E, pi, obs):
    N, total = P.shape[0], 0.0
    for s in itertools.product(range(N), repeat=len(obs)):
        p = pi[s[0]] * E[s[0], obs[0]]
        for t in range(1, len(obs)):
            p *= P[s[t - 1], s[t]] * E[s[t], obs[t]]
        total += p
    return total


P = np.array([[0.7, 0.2, 0.1], [0.2, 0.6, 0.2], [0.1, 0.3, 0.6]])
E = np.array([[0.7, 0.2, 0.1], [0.2, 0.6, 0.2], [0.1, 0.2, 0.7]])
pi = np.array([0.4, 0.3, 0.3])
obs = [0, 1, 2, 2, 1, 0]

alpha, c, ll = forward(P, E, pi, obs)
print("Forward   :", np.exp(ll))
print("BruteForce:", brute_force(P, E, pi, obs))
assert np.isclose(np.exp(ll), brute_force(P, E, pi, obs))
assert np.allclose(alpha.sum(axis=1), 1)
print("OK")