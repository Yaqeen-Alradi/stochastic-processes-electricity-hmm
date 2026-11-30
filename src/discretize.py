
import pandas as pd
from pathlib import Path


# --------------------------------------------------
# Configuration
# --------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent.parent

INPUT_FILE = (
    BASE_DIR / "data" / "processed"
    / "electricity_april_2008.csv"
)

OUTPUT_FILE = (
    BASE_DIR / "data" / "processed"
    / "electricity_observations.csv"
)

TARGET_COLUMN = "Global_active_power"

# Observation symbols
LOW = 0
MEDIUM = 1
HIGH = 2


# --------------------------------------------------
# Discretization
# --------------------------------------------------

def discretize_dataset():

    print("Loading validated electricity dataset...")

    df = pd.read_csv(
        INPUT_FILE,
        parse_dates=["timestamp"]
    )

    power = df[TARGET_COLUMN]

    # Calculate thresholds from the selected dataset
    lower_threshold = power.quantile(1 / 3)
    upper_threshold = power.quantile(2 / 3)

    print("\nDISCRETIZATION THRESHOLDS")
    print("-" * 40)

    print(f"Low / Medium: {lower_threshold:.4f} kW")
    print(f"Medium / High: {upper_threshold:.4f} kW")

    # Convert continuous consumption into discrete symbols
    df["observation"] = LOW

    df.loc[
        power > lower_threshold,
        "observation"
    ] = MEDIUM

    df.loc[
        power > upper_threshold,
        "observation"
    ] = HIGH

    # Add readable labels
    labels = {
        LOW: "Low",
        MEDIUM: "Medium",
        HIGH: "High"
    }

    df["state_label"] = df["observation"].map(labels)

    # Keep chronological order
    df = df.sort_values(
        "timestamp"
    ).reset_index(drop=True)

    # --------------------------------------------------
    # Validate observations
    # --------------------------------------------------

    if df["observation"].isna().any():
        raise ValueError("Missing observation symbols found.")

    if not set(df["observation"].unique()).issubset(
        {LOW, MEDIUM, HIGH}
    ):
        raise ValueError("Invalid observation symbols found.")

    # --------------------------------------------------
    # Display results
    # --------------------------------------------------

    print("\nOBSERVATION DISTRIBUTION")
    print("-" * 40)

    counts = df["state_label"].value_counts()

    for label in ["Low", "Medium", "High"]:
        count = int(counts.get(label, 0))
        percentage = count / len(df) * 100

        print(
            f"{label}: {count:,} "
            f"({percentage:.2f}%)"
        )

    print(f"\nTotal observations: {len(df):,}")

    # --------------------------------------------------
    # Save HMM input dataset
    # --------------------------------------------------

    output = df[
        [
            "timestamp",
            TARGET_COLUMN,
            "observation",
            "state_label"
        ]
    ]

    output.to_csv(
        OUTPUT_FILE,
        index=False
    )

    print("\nDiscretization completed successfully!")
    print(f"Output: {OUTPUT_FILE}")


if __name__ == "__main__":
    discretize_dataset()
