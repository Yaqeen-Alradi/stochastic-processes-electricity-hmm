"""
R8 - Using the learned model.
Calculate the likelihood of a NEW observation sequence using the trained HMM.

Run from the project root:   python src/evaluate.py
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd

from forward import sequence_likelihood

BASE_DIR = Path(__file__).resolve().parent.parent
OBS_FILE = BASE_DIR / "data" / "processed" / "electricity_observations.csv"
TRAINED_FILE = BASE_DIR / "docs" / "trained_params.json"

LENGTH = 1440                      # one day = 1440 minutes
rng = np.random.default_rng(42)

# 1) load the trained model (P, E, pi) and the observations
with open(TRAINED_FILE) as f:
    params = json.load(f)
P, E, pi = np.array(params["P"]), np.array(params["E"]), np.array(params["pi"])

obs = pd.read_csv(OBS_FILE)["observation"].to_numpy(dtype=int)

# 2) build the sequences to test
real = obs[-LENGTH:]                              # a real day (last day of the month)
shuffled = rng.permutation(real)                  # same symbols, random order
random_seq = rng.integers(0, 3, size=LENGTH)      # completely random symbols

sequences = {
    "Real day": real,
    "Shuffled day": shuffled,
    "Random sequence": random_seq,
}

# 3) likelihood of each sequence under the trained model
print(f"Sequence length = {LENGTH}\n")
print(f"{'Sequence':18s} {'log-likelihood':>15s} {'per observation':>16s}")
for name, seq in sequences.items():
    loglik, lik = sequence_likelihood(P, E, pi, seq)
    print(f"{name:18s} {loglik:15.2f} {loglik / LENGTH:16.4f}")

print("\nNote: the likelihood itself is extremely small (almost 0) for long "
      "sequences, so we compare log-likelihoods. Higher (closer to 0) = "
      "the model explains the sequence better.")
