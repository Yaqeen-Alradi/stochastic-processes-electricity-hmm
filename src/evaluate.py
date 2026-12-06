"""
R8 - Using the learned model on NEW data (never used in training).

Training data : April 2008.     New data : May 2008 
discretized with the SAME thresholds that were computed on April.


"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from forward import sequence_likelihood
from viterbi import viterbi

BASE_DIR = Path(__file__).resolve().parent.parent
RAW_FILE = BASE_DIR / "data" / "raw" / "household_power_consumption.txt"
TRAIN_CSV = BASE_DIR / "data" / "processed" / "electricity_april_2008.csv"
TRAINED_FILE = BASE_DIR / "docs" / "trained_params.json"
OUT_JSON = BASE_DIR / "docs" / "evaluation_results.json"
OUT_PLOT = BASE_DIR / "docs" / "viterbi_day.png"

NEW_MONTH = ("2008-05-01", "2008-06-01")
EXAMPLE_DAY = "2008-05-15"
STATES = ["S0_Idle", "S1_Normal", "S2_Peak"]
SYMBOLS = ["Low", "Medium", "High"]
rng = np.random.default_rng(42)

# 1) trained model and the training thresholds (April)
with open(TRAINED_FILE) as f:
    params = json.load(f)
P, E, pi = (np.array(params[k]) for k in ("P", "E", "pi"))
train_power = pd.read_csv(TRAIN_CSV)["Global_active_power"]
low_thr, high_thr = train_power.quantile(1 / 3), train_power.quantile(2 / 3)
print(f"Thresholds from April: {low_thr:.3f} / {high_thr:.3f} kW")


def discretize(power):
    return np.where(power > high_thr, 2, np.where(power > low_thr, 1, 0))


# 2) load the NEW month; keep only days with no missing value
df = pd.read_csv(RAW_FILE, sep=";", na_values=["?"],
                 usecols=["Date", "Time", "Global_active_power"])
df["timestamp"] = pd.to_datetime(df["Date"] + " " + df["Time"],
                                 format="%d/%m/%Y %H:%M:%S")
df = df[(df.timestamp >= NEW_MONTH[0]) & (df.timestamp < NEW_MONTH[1])]
df = df.sort_values("timestamp")
df["day"] = df.timestamp.dt.date
days = {}
for day, g in df.groupby("day"):
    if len(g) == 1440 and g.Global_active_power.notna().all():
        days[day] = discretize(g.Global_active_power.to_numpy())
print(f"New month: {df.day.nunique()} days, {len(days)} complete days used "
      f"({df.day.nunique() - len(days)} skipped because of missing values)")

# 3) likelihood of every new day + two baselines of the SAME day
LENGTH = 1440
rows = []
for day, seq in days.items():
    ll_real, _ = sequence_likelihood(P, E, pi, seq)
    ll_shuf, _ = sequence_likelihood(P, E, pi, rng.permutation(seq))
    ll_rand, _ = sequence_likelihood(P, E, pi, rng.integers(0, 3, LENGTH))
    rows.append((str(day), ll_real / LENGTH, ll_shuf / LENGTH, ll_rand / LENGTH))
res = pd.DataFrame(rows, columns=["day", "real", "shuffled", "random"])

train_obs = pd.read_csv(BASE_DIR / "data" / "processed"
                        / "electricity_observations.csv")["observation"].to_numpy()
train_ll = sequence_likelihood(P, E, pi, train_obs)[0] / len(train_obs)

print(f"\nLog-likelihood PER OBSERVATION")
print(f"Training month (April)        : {train_ll:8.4f}")
print(f"New days (May) - real         : {res.real.mean():8.4f}  "
      f"(min {res.real.min():.4f}, max {res.real.max():.4f})")
print(f"New days (May) - shuffled     : {res.shuffled.mean():8.4f}")
print(f"New days (May) - random       : {res.random.mean():8.4f}")
print(f"Days where real beats shuffled AND random: "
      f"{int(((res.real > res.shuffled) & (res.real > res.random)).sum())}"
      f"/{len(res)}")

# 4) Viterbi on one new day
day = pd.Timestamp(EXAMPLE_DAY).date()
seq = days[day]
path, logp = viterbi(P, E, pi, seq)
agree = float((path == seq).mean())
print(f"\nViterbi on {day}: log P(best path, obs) = {logp:.2f}")
print(f"Share of minutes where decoded state matches the observed symbol: "
      f"{agree:.2%}")
print("Minutes spent in each state:",
      dict(zip(STATES, np.bincount(path, minlength=3).tolist())))
switches = int((np.diff(path) != 0).sum())
print(f"State switches during the day: {switches}")

fig, ax = plt.subplots(2, 1, figsize=(12, 5), sharex=True)
x = np.arange(LENGTH) / 60
ax[0].step(x, seq, where="post"); ax[0].set_yticks([0, 1, 2])
ax[0].set_yticklabels(SYMBOLS); ax[0].set_title(f"Observed symbols - {day}")
ax[1].step(x, path, where="post", color="tab:red"); ax[1].set_yticks([0, 1, 2])
ax[1].set_yticklabels(STATES); ax[1].set_title("Viterbi decoded hidden states")
ax[1].set_xlabel("Hour of day"); ax[1].set_xlim(0, 24)
for a in ax:
    a.grid(True)
fig.tight_layout(); fig.savefig(OUT_PLOT, dpi=150); plt.close(fig)

with open(OUT_JSON, "w") as f:
    json.dump({
        "train_loglik_per_obs": train_ll,
        "new_days_used": len(days),
        "mean_loglik_per_obs": {"real": res.real.mean(),
                                "shuffled": res.shuffled.mean(),
                                "random": res.random.mean()},
        "days_real_beats_both": int(((res.real > res.shuffled)
                                     & (res.real > res.random)).sum()),
        "viterbi_day": str(day), "viterbi_logprob": logp,
        "viterbi_match_with_symbols": agree,
        "viterbi_state_counts": np.bincount(path, minlength=3).tolist(),
        "viterbi_switches": switches}, f, indent=2)
print(f"\nSaved: {OUT_JSON}\nSaved: {OUT_PLOT}")
