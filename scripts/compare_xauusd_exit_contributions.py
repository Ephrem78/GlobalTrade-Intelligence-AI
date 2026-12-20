import pandas as pd
from pathlib import Path

from train_xauusd_baseline import create_chronological_splits

DATA_DIR = Path("data/processed")

DATASETS = {
    "4R": DATA_DIR / "xauusd_m15_dataset_4r.parquet",
    "2R": DATA_DIR / "xauusd_m15_dataset_2r.parquet",
}

def load_validation(path):
    data = pd.read_parquet(path)

    datetime_columns = [
        "signal_time",
        "long_exit_candle_start",
        "short_exit_candle_start",
    ]

    for column in datetime_columns:
        data[column] = pd.to_datetime(data[column], utc=True)

    data = data.sort_values("signal_time").reset_index(drop=True)

    train, validation, test = create_chronological_splits(data)

    print(f"\n{path.stem}")
    print(f"Training rows: {len(train)}")
    print(f"Validation rows: {len(validation)}")
    print(f"Test rows reserved: {len(test)}")

    return validation

def analyze(frame, dataset_name):
    print(f"\n{'=' * 70}")
    print(f"{dataset_name} — COMMON VALIDATION OBSERVATIONS")
    print("=" * 70)

    for direction in ("long", "short"):
        pnl_column = f"{direction}_pnl"
        reason_column = f"{direction}_exit_reason"
        profitable_column = f"{direction}_profitable"

        result = frame.groupby(reason_column).agg(
            trades=(pnl_column, "size"),
            profitable_rate=(profitable_column, "mean"),
            average_pnl=(pnl_column, "mean"),
            total_pnl=(pnl_column, "sum"),
        )

        print(f"\n{direction.upper()}")
        print(result.to_string(float_format=lambda x: f"{x:.4f}"))
        print(f"Overall trades: {len(frame)}")
        print(f"Overall average P&L: {frame[pnl_column].mean():.4f}")
        print(f"Overall total P&L: {frame[pnl_column].sum():.4f}")

validations = {
    name: load_validation(path)
    for name, path in DATASETS.items()
}

common_times = set(validations["4R"]["signal_time"]) & set(
    validations["2R"]["signal_time"]
)

print("\nCOMMON TIMESTAMP CHECK")
print(f"4R validation rows: {len(validations['4R'])}")
print(f"2R validation rows: {len(validations['2R'])}")
print(f"Common validation timestamps: {len(common_times)}")

for name, validation in validations.items():
    common = validation[
        validation["signal_time"].isin(common_times)
    ].copy()

    analyze(common, name)

print("\nTest observations were not analyzed.")
