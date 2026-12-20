import pandas as pd
from train_xauusd_baseline import (
    create_chronological_splits,
    load_dataset,
)

data = load_dataset()
train, validation, _ = create_chronological_splits(data)

for name, frame in (("TRAIN", train), ("VALIDATION", validation)):
    print(f"\n{name}")
    print("=" * 70)

    for direction in ("long", "short"):
        exit_time = pd.to_datetime(
            frame[f"{direction}_exit_candle_start"],
            utc=True,
        )
        entry_time = pd.to_datetime(frame["entry_time"], utc=True)

        holding_hours = (
            exit_time - entry_time
        ).dt.total_seconds() / 3600

        result = frame.assign(holding_hours=holding_hours)

        print(f"\n{direction.upper()}")
        print(
            result.groupby(
                f"{direction}_exit_reason",
                observed=True,
            ).agg(
                trades=(f"{direction}_pnl", "size"),
                profitable_rate=(f"{direction}_profitable", "mean"),
                average_pnl=(f"{direction}_pnl", "mean"),
                average_holding_hours=("holding_hours", "mean"),
            ).to_string(float_format=lambda x: f"{x:.4f}")
        )

        print(f"Overall average holding hours: {holding_hours.mean():.4f}")

print("\nTest data was not used.")
