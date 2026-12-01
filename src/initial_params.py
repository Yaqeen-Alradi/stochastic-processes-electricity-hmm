import json
import numpy as np
import pandas as pd

df = pd.read_csv("data/processed/electricity_observations.csv",
                 parse_dates=["timestamp"])
obs = df["observation"].to_numpy()
hour = df["timestamp"].dt.hour

SYMBOLS = ["Low", "Medium", "High"]
STATES = ["S0_Idle", "S1_Normal", "S2_Peak"]

# ---------- pi: from the first reading ----------
first = int(obs[0])
pi = np.full(3, 0.2)
pi[first] = 0.6                     
pi = pi / pi.sum()

# ---------- E: symbol distribution per time-of-day period ----------
periods = {
    "S0_Idle":   (hour >= 0) & (hour < 6),    # night
    "S1_Normal": (hour >= 6) & (hour < 18),   # daytime
    "S2_Peak":   (hour >= 18),                # evening
}
E_raw = np.zeros((3, 3))
for i, name in enumerate(STATES):
    E_raw[i] = np.bincount(obs[periods[name].to_numpy()], minlength=3)
E_raw = E_raw / E_raw.sum(axis=1, keepdims=True)
E = E_raw + 0.02                      
E = E / E.sum(axis=1, keepdims=True)

# ---------- P: staying probability from average run length ----------
run_id = (pd.Series(obs) != pd.Series(obs).shift()).cumsum()
runs = pd.DataFrame({"sym": obs, "run": run_id}).groupby("run")["sym"].agg(["first", "size"])
mean_run = runs.groupby("first")["size"].mean()
stay_raw = 1 - 1 / mean_run.reindex([0, 1, 2]).to_numpy()
stay = np.clip(stay_raw, 0.80, 0.95)  

leave = np.array([[0, 0.7, 0.3],
                  [0.5, 0, 0.5],
                  [0.3, 0.7, 0]])     
P = leave * (1 - stay)[:, None]
P[np.arange(3), np.arange(3)] = stay

# ---------- print ----------
np.set_printoptions(precision=3, suppress=True)
print("Mean run length (Low, Medium, High):", mean_run.to_numpy().round(1))
print("Raw stay prob:", stay_raw.round(3), "-> used:", stay.round(3))
print("\npi:", pi, "sum =", pi.sum())
print("\nE_raw (before smoothing):\n", E_raw)
print("\nE (initial):\n", E, "\nrow sums:", E.sum(axis=1))
print("\nP (initial):\n", P, "\nrow sums:", P.sum(axis=1))

with open("docs/initial_params.json", "w") as f:
    json.dump({"pi": pi.tolist(), "P": P.tolist(), "E": E.tolist(),
               "states": STATES, "symbols": SYMBOLS}, f, indent=2)
print("\nSaved: docs/initial_params.json")