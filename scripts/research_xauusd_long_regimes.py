import pandas as pd

from train_xauusd_baseline import (
    create_chronological_splits,
    load_dataset,
)

data = load_dataset()
train, validation, test = create_chronological_splits(data)

for name, frame in (
    ("TRAIN", train),
    ("VALIDATION", validation),
):
    print(f"\n{name} — LONG RESULTS BY VOLATILITY REGIME")
    print("=" * 65)

    results = (
        frame.groupby("atr_regime", observed=True)
        .agg(
            observations=("long_pnl", "size"),
            profitable_rate=("long_profitable", "mean"),
            average_pnl=("long_pnl", "mean"),
            median_pnl=("long_pnl", "median"),
            total_pnl=("long_pnl", "sum"),
        )
        .sort_index()
    )

    print(results.to_string(float_format=lambda x: f"{x:.4f}"))

print("\nTest data was not used.")
