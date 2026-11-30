
import pandas as pd
from pathlib import Path


BASE_DIR = Path(__file__).resolve().parent.parent

DATA_FILE = (
    BASE_DIR / "data" / "raw"
    / "household_power_consumption.txt"
)

CHUNK_SIZE = 100_000


def analyze_periods():

    monthly_stats = {}

    for chunk in pd.read_csv(
        DATA_FILE,
        sep=";",
        na_values=["?"],
        usecols=["Date", "Time", "Global_active_power"],
        chunksize=CHUNK_SIZE
    ):

        chunk["timestamp"] = pd.to_datetime(
            chunk["Date"] + " " + chunk["Time"],
            format="%d/%m/%Y %H:%M:%S",
            errors="coerce"
        )

        chunk["Global_active_power"] = pd.to_numeric(
            chunk["Global_active_power"],
            errors="coerce"
        )

        chunk["month"] = (
            chunk["timestamp"].dt.to_period("M")
        )

        for month, group in chunk.groupby("month"):

            if pd.isna(month):
                continue

            if month not in monthly_stats:
                monthly_stats[month] = {
                    "total": 0,
                    "missing": 0,
                    "valid": 0,
                    "power_sum": 0.0
                }

            stats = monthly_stats[month]

            stats["total"] += len(group)

            valid = group["Global_active_power"].dropna()

            stats["valid"] += len(valid)
            stats["missing"] += group[
                "Global_active_power"
            ].isna().sum()

            stats["power_sum"] += valid.sum()

    print("\nMONTHLY DATASET ANALYSIS")
    print("=" * 75)

    for month in sorted(monthly_stats):

        stats = monthly_stats[month]

        missing_percentage = (
            stats["missing"] / stats["total"] * 100
        )

        mean_power = (
            stats["power_sum"] / stats["valid"]
            if stats["valid"] else 0
        )

        print(
            f"{month} | "
            f"Total: {stats['total']:6,} | "
            f"Valid: {stats['valid']:6,} | "
            f"Missing: {stats['missing']:5,} "
            f"({missing_percentage:.2f}%) | "
            f"Mean: {mean_power:.4f} kW"
        )

    print("\nAnalysis completed.")


if __name__ == "__main__":
    analyze_periods()
