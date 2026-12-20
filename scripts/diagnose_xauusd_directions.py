
import pandas as pd
from sklearn.feature_selection import mutual_info_classif
from scripts.train_xauusd_baseline import (
    load_dataset,
    create_chronological_splits,
)

data = load_dataset()

train, validation, test = create_chronological_splits(data)

FEATURE_COLUMNS = [
    "candle_body_atr",
    "candle_range_atr",
    "upper_wick_atr",
    "lower_wick_atr",
    "log_return",
    "momentum_4",
    "atr_percentage",
    "spread_atr",
    "atr_regime",
]

print("\nDATASET PARTITIONS")
print("Training:", len(train))
print("Validation:", len(validation))
print("Test:", len(test))

print("\nDIRECTIONAL LABEL ANALYSIS — TRAINING ONLY")

for direction in ["long", "short"]:
    target = f"{direction}_profitable"

    if target not in train.columns:
        print(f"\nMissing target: {target}")
        continue

    labels = train[target].dropna()
    counts = labels.value_counts().sort_index()

    print(f"\n{direction.upper()}")
    print("Observations:", len(labels))
    print("Unprofitable:", counts.get(0, 0))
    print("Profitable:", counts.get(1, 0))
    print("Profitable rate:", round(labels.mean(), 4))
    print("Missing labels:", train[target].isna().sum())

    pnl_column = f"{direction}_pnl"

    if pnl_column in train.columns:
        pnl = train[pnl_column].dropna()
        print("Average P&L:", round(pnl.mean(), 5))
        print("Median P&L:", round(pnl.median(), 5))

    reason_column = f"{direction}_exit_reason"

    if reason_column in train.columns:
        print("Exit reasons:")
        print(train[reason_column].value_counts().to_string())

    if pnl_column in train.columns and reason_column in train.columns:
        outcomes = train[
            [target, pnl_column, reason_column]
        ].dropna()

        actual_profitable = outcomes[pnl_column] > 0

        disagreements = (
            outcomes[target].astype(bool) != actual_profitable
        ).sum()

        print("Label/P&L disagreements:", disagreements)

        print("\nProfitable rate by exit reason:")
        print(
            outcomes.groupby(reason_column)[target]
            .mean()
            .round(4)
            .to_string()
        )

        print("\nP&L by exit reason:")
        print(
            outcomes.groupby(reason_column)[pnl_column]
            .agg(["count", "mean", "median"])
            .round(5)
            .to_string()
        )

        print("\nMUTUAL INFORMATION — LONG VS SHORT")

        for direction in ["long", "short"]:
            target = f"{direction}_profitable"

            experiment_data = train[
                FEATURE_COLUMNS + [target]
            ].dropna()

            X = experiment_data[FEATURE_COLUMNS]
            y = experiment_data[target].astype(int)

            scores = mutual_info_classif(
                X,
                y,
                random_state=42,
            )

            results = pd.Series(
                scores,
                index=FEATURE_COLUMNS,
            ).sort_values(ascending=False)

            print(f"\n{direction.upper()} FEATURE SCORES")
            print(results.round(6).to_string())

print("\nDIAGNOSIS COMPLETE")
