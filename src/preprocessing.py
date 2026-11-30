
import pandas as pd
from pathlib import Path


# --------------------------------------------------
# Configuration
# --------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent.parent

DATA_FILE = (
    BASE_DIR
    / "data"
    / "raw"
    / "household_power_consumption.txt"
)

CHUNK_SIZE = 100_000

TARGET_COLUMN = "Global_active_power"


# --------------------------------------------------
# Dataset inspection
# --------------------------------------------------

def inspect_dataset():

    if not DATA_FILE.exists():
        raise FileNotFoundError(
            f"Dataset not found: {DATA_FILE}"
        )

    print("=" * 60)
    print("ELECTRICITY DATASET INSPECTION")
    print("=" * 60)

    # File information
    file_size_mb = DATA_FILE.stat().st_size / (1024 ** 2)

    print(f"\nFile: {DATA_FILE.name}")
    print(f"File size: {file_size_mb:.2f} MB")

    # Read a small sample first
    sample = pd.read_csv(
        DATA_FILE,
        sep=";",
        na_values=["?"],
        nrows=5
    )

    print("\n1. COLUMN NAMES")
    print("-" * 40)

    for column in sample.columns:
        print(column)

    print("\n2. FIRST FIVE ROWS")
    print("-" * 40)
    print(sample.to_string(index=False))

    print("\n3. DATA TYPES")
    print("-" * 40)
    print(sample.dtypes)

    # Confirm the target column exists
    if TARGET_COLUMN not in sample.columns:
        raise ValueError(
            f"Target column '{TARGET_COLUMN}' not found."
        )

    # Process the complete file in chunks
    print("\n4. FULL DATASET STATISTICS")
    print("-" * 40)

    total_rows = 0
    missing_values = {}
    power_sum = 0.0
    power_count = 0
    power_min = float("inf")
    power_max = float("-inf")

    for chunk in pd.read_csv(
        DATA_FILE,
        sep=";",
        na_values=["?"],
        chunksize=CHUNK_SIZE
    ):

        total_rows += len(chunk)

        # Count missing values in every column
        for column in chunk.columns:
            missing_values[column] = (
                missing_values.get(column, 0)
                + int(chunk[column].isna().sum())
            )

        # Analyze the target electricity column
        power = pd.to_numeric(
            chunk[TARGET_COLUMN],
            errors="coerce"
        )

        valid_power = power.dropna()

        if not valid_power.empty:
            power_sum += valid_power.sum()
            power_count += len(valid_power)

            power_min = min(
                power_min,
                valid_power.min()
            )

            power_max = max(
                power_max,
                valid_power.max()
            )

    print(f"Total observations: {total_rows:,}")

    print("\n5. MISSING VALUES")
    print("-" * 40)

    for column, count in missing_values.items():
        percentage = (
            count / total_rows * 100
            if total_rows else 0
        )

        print(
            f"{column}: {count:,} "
            f"({percentage:.2f}%)"
        )

    print("\n6. TARGET COLUMN STATISTICS")
    print("-" * 40)

    print(f"Column: {TARGET_COLUMN}")
    print(f"Valid observations: {power_count:,}")

    if power_count:
        print(f"Minimum: {power_min:.4f} kW")
        print(f"Maximum: {power_max:.4f} kW")
        print(f"Mean: {power_sum / power_count:.4f} kW")

    print("\nInspection completed successfully.")


if __name__ == "__main__":
    inspect_dataset()
