
import pandas as pd
from pathlib import Path


# --------------------------------------------------
# Configuration
# --------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent.parent

RAW_FILE = (
    BASE_DIR / "data" / "raw"
    / "household_power_consumption.txt"
)

OUTPUT_DIR = BASE_DIR / "data" / "processed"

SELECTED_MONTH = "2008-04"

TARGET_COLUMN = "Global_active_power"

EXPECTED_ROWS = 30 * 24 * 60


# --------------------------------------------------
# Dataset preparation
# --------------------------------------------------

def prepare_dataset():

    print("Loading selected electricity measurements...")

    df = pd.read_csv(
        RAW_FILE,
        sep=";",
        na_values=["?"],
        usecols=["Date", "Time", TARGET_COLUMN]
    )

    # Parse timestamps
    df["timestamp"] = pd.to_datetime(
        df["Date"] + " " + df["Time"],
        format="%d/%m/%Y %H:%M:%S",
        errors="coerce"
    )

    # Ensure numerical consumption values
    df[TARGET_COLUMN] = pd.to_numeric(
        df[TARGET_COLUMN],
        errors="coerce"
    )

    # Select April 2008
    df = df[
        df["timestamp"].dt.strftime("%Y-%m")
        == SELECTED_MONTH
    ].copy()

    # Sort chronologically
    df = df.sort_values("timestamp").reset_index(drop=True)

    # --------------------------------------------------
    # Validation
    # --------------------------------------------------

    print("\nDATASET VALIDATION")
    print("-" * 45)

    missing = df[TARGET_COLUMN].isna().sum()

    duplicate_timestamps = df["timestamp"].duplicated().sum()

    time_differences = df["timestamp"].diff().dropna()

    incorrect_intervals = (
        time_differences != pd.Timedelta(minutes=1)
    ).sum()

    print(f"Selected month: {SELECTED_MONTH}")
    print(f"Total observations: {len(df):,}")
    print(f"Expected observations: {EXPECTED_ROWS:,}")
    print(f"Missing consumption values: {missing}")
    print(f"Duplicate timestamps: {duplicate_timestamps}")
    print(f"Incorrect one-minute intervals: {incorrect_intervals}")

    if len(df) != EXPECTED_ROWS:
        raise ValueError("Unexpected number of observations.")

    if missing != 0:
        raise ValueError("Missing consumption values detected.")

    if duplicate_timestamps != 0:
        raise ValueError("Duplicate timestamps detected.")

    if incorrect_intervals != 0:
        raise ValueError("Missing or irregular time intervals detected.")

    # --------------------------------------------------
    # Consumption statistics
    # --------------------------------------------------

    power = df[TARGET_COLUMN]

    print("\nCONSUMPTION STATISTICS")
    print("-" * 45)

    print(f"Minimum: {power.min():.4f} kW")
    print(f"Maximum: {power.max():.4f} kW")
    print(f"Mean: {power.mean():.4f} kW")
    print(f"Median: {power.median():.4f} kW")

    print("\nCONSUMPTION QUANTILES")
    print("-" * 45)

    quantiles = power.quantile([1/3, 2/3])

    print(f"33.33%: {quantiles.iloc[0]:.4f} kW")
    print(f"66.67%: {quantiles.iloc[1]:.4f} kW")

    # --------------------------------------------------
    # Save validated data
    # --------------------------------------------------

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    output = df[["timestamp", TARGET_COLUMN]].copy()

    output.to_csv(
        OUTPUT_DIR / "electricity_april_2008.csv",
        index=False
    )

    print("\nDataset prepared successfully!")
    print(
        "Saved to:",
        OUTPUT_DIR / "electricity_april_2008.csv"
    )


if __name__ == "__main__":
    prepare_dataset()
