import sys, os
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from train import baum_welch

# ---- small reproducible sequence drawn from a known sticky 3-state HMM ----
P_TRUE = np.array([[0.90, 0.08, 0.02], [0.05, 0.90, 0.05], [0.02, 0.08, 0.90]])
E_TRUE = np.array([[0.80, 0.15, 0.05], [0.10, 0.80, 0.10], [0.05, 0.15, 0.80]])


def make_obs(T=300, seed=0):
    rng = np.random.default_rng(seed)
    s, obs = 1, []
    for _ in range(T):
        obs.append(rng.choice(3, p=E_TRUE[s]))
        s = rng.choice(3, p=P_TRUE[s])
    return np.array(obs)


# a different, imperfect starting point (rows sum to 1)
P0 = np.array([[0.6, 0.3, 0.1], [0.3, 0.4, 0.3], [0.1, 0.3, 0.6]])
E0 = np.array([[0.5, 0.3, 0.2], [0.3, 0.4, 0.3], [0.2, 0.3, 0.5]])
PI0 = np.array([0.3, 0.4, 0.3])
OBS = make_obs()


def test_loglik_never_decreases():
    _, _, _, ll, _ = baum_welch(OBS, P0, E0, PI0, verbose=False)
    assert len(ll) > 1
    assert np.all(np.diff(ll) > -1e-8)      # EM guarantee (up to rounding)
    assert ll[-1] > ll[0]                   # training actually improved


def test_trained_parameters_are_valid_distributions():
    P, E, pi, _, _ = baum_welch(OBS, P0, E0, PI0, verbose=False)
    assert np.allclose(P.sum(axis=1), 1)
    assert np.allclose(E.sum(axis=1), 1)
    assert np.isclose(pi.sum(), 1)
    assert np.all(P >= 0) and np.all(E >= 0) and np.all(pi >= 0)


def test_converged_flag_true_when_it_converges():
    _, _, _, ll, converged = baum_welch(OBS, P0, E0, PI0,
                                        max_iter=500, tol=1e-3, verbose=False)
    assert converged is True
    assert len(ll) < 500
    assert abs(ll[-1] - ll[-2]) < 1e-3      # the stopping criterion held


def test_converged_flag_false_when_max_iter_too_small():
    _, _, _, ll, converged = baum_welch(OBS, P0, E0, PI0,
                                        max_iter=2, tol=1e-12, verbose=False)
    assert converged is False
    assert len(ll) == 2                     # stopped by max_iter


def test_input_parameters_are_not_modified():
    P_before, E_before, pi_before = P0.copy(), E0.copy(), PI0.copy()
    baum_welch(OBS, P0, E0, PI0, verbose=False)
    assert np.array_equal(P0, P_before)
    assert np.array_equal(E0, E_before)
    assert np.array_equal(PI0, pi_before)