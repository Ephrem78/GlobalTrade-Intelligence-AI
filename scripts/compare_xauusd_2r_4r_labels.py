import pandas as pd

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data" / "processed"

DATASETS = {
    "4R": DATA_DIR / "xauusd_m15_dataset_4r.parquet",
    "2R": DATA_DIR / "xauusd_m15_dataset_2r.parquet",
}

def load_and_split(path):
    data = pd.read_parquet(path)

    data["signal_time"] = pd.to_datetime(
        data["signal_time"], utc=True
    )

    data = data.sort_values("signal_time").reset_index(drop=True)

    train_end = int(len(data) * 0.70)
    validation_end = int(len(data) * 0.85)

    train = data.iloc[:train_end].copy()
    validation = data.iloc[train_end:validation_end].copy()

    validation_start = validation["signal_time"].min()

    train_exit = pd.concat([
        pd.to_datetime(train["long_exit_candle_start"], utc=True),
        pd.to_datetime(train["short_exit_candle_start"], utc=True),
    ], axis=1).max(axis=1)

    train = train.loc[train_exit < validation_start].copy()

    test_start = data.iloc[validation_end]["signal_time"]

    validation_exit = pd.concat([
        pd.to_datetime(validation["long_exit_candle_start"], utc=True),
        pd.to_datetime(validation["short_exit_candle_start"], utc=True),
    ], axis=1).max(axis=1)

    validation = validation.loc[
        validation_exit < test_start
    ].copy()

    return train, validation

def report(frame, dataset_name, period):
    print(f"\n{dataset_name} — {period}")
    print("-" * 75)

    for direction in ("long", "short"):
        pnl = frame[f"{direction}_pnl"]
        profitable = frame[f"{direction}_profitable"]
        reason = frame[f"{direction}_exit_reason"]

        print(f"\n{direction.upper()}")
        print(f"Trades: {len(frame)}")
        print(f"Profitable rate: {profitable.mean():.4f}")
        print(f"Average P&L: {pnl.mean():.4f}")
        print(f"Median P&L: {pnl.median():.4f}")

        print("Exit distribution:")
        print(
            reason.value_counts()
            .reindex(["SL", "TP", "TIME"], fill_value=0)
            .to_string()
        )

for name, path in DATASETS.items():
    train, validation = load_and_split(path)

    print("\n" + "=" * 75)
    print(f"DATASET: {name}")
    print(f"Training observations: {len(train)}")
    print(f"Validation observations: {len(validation)}")

    report(train, name, "TRAIN")
    report(validation, name, "VALIDATION")

print("\nTest data was not used.")
