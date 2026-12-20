import numpy as np
import pandas as pd

from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import brier_score_loss, roc_auc_score

from scripts.train_xauusd_baseline import (
    FEATURE_COLUMNS,
    create_chronological_splits,
    load_dataset,
)


TARGET = "short_profitable"
PNL = "short_pnl"

EXPERIMENT_FEATURES = [
    "rally_return_8",
    "rally_bullish_candles_8",
    "rally_efficiency_8",
    "first_red_after_rally",
]


def add_first_red_after_rally_features(data):
    data = data.copy()

    # Each session is separated when there is a gap
    # greater than 15 minutes.
    session_id = (
        data["signal_time"]
        .diff()
        .ne(pd.Timedelta(minutes=15))
        .cumsum()
    )

    grouped_close = data.groupby(session_id)["close_bid"]

    # A candle is bullish when its close is above its open.
    bullish = data["close_bid"] > data["open_bid"]

    # A candle is bearish when its close is below its open.
    bearish = data["close_bid"] < data["open_bid"]

    grouped_bullish = bullish.groupby(session_id)

    # 1. Return over the eight candles BEFORE the current candle.
    data["rally_return_8"] = grouped_close.transform(
        lambda series: series.pct_change(8).shift(1)
    )

    # 2. Number of bullish candles among those previous eight.
    data["rally_bullish_candles_8"] = (
        grouped_bullish.transform(
            lambda series: (
                series.shift(1)
                .rolling(window=8, min_periods=8)
                .sum()
            )
        )
    )

    # 3. Rally efficiency:
    # Net upward movement divided by total absolute movement.
    # A higher value means a more consistent upward movement.
    one_candle_returns = grouped_close.transform(
        lambda series: series.pct_change()
    )

    absolute_return_sum = (
        one_candle_returns.abs()
        .groupby(session_id)
        .transform(
            lambda series: (
                series.rolling(window=8, min_periods=8)
                .sum()
                .shift(1)
            )
        )
    )

    data["rally_efficiency_8"] = (
        data["rally_return_8"].abs()
        / absolute_return_sum.replace(0, np.nan)
    )

    # The four candles immediately before the current candle
    # must all be bullish.
    previous_four_bullish = (
        grouped_bullish.transform(
            lambda series: (
                series.shift(1)
                .rolling(window=4, min_periods=4)
                .sum()
            )
        )
        == 4
    )

    # 4. First bearish candle after an extended rally.
    data["first_red_after_rally"] = (
        bearish
        & (data["rally_return_8"] > 0)
        & (data["rally_bullish_candles_8"] >= 5)
        & previous_four_bullish
    ).astype("int8")

    return data


def create_model():
    return HistGradientBoostingClassifier(
        max_iter=100,
        learning_rate=0.1,
        max_leaf_nodes=15,
        l2_regularization=1.0,
        random_state=42,
    )


def evaluate_model(name, train, validation, features):
    model = create_model()

    model.fit(
        train[features],
        train[TARGET],
    )

    probabilities = model.predict_proba(
        validation[features]
    )[:, 1]

    print(f"\n{name}")
    print("-" * 55)
    print("ROC-AUC:", round(
        roc_auc_score(validation[TARGET], probabilities), 4
    ))
    print("Brier score:", round(
        brier_score_loss(validation[TARGET], probabilities), 4
    ))

    ranked_indices = probabilities.argsort()[::-1]

    for fraction in (0.10, 0.20):
        selected_count = max(
            1, int(len(validation) * fraction)
        )

        selected_indices = ranked_indices[:selected_count]

        selected_pnl = validation[PNL].iloc[selected_indices]

        print(f"\nTop {fraction:.0%} predictions")
        print("Selected:", len(selected_pnl))
        print("Profitable rate:", round(
            (selected_pnl > 0).mean(), 4
        ))
        print("Average P&L:", round(
            selected_pnl.mean(), 4
        ))
        print("Total P&L:", round(
            selected_pnl.sum(), 4
        ))

    return model


def main():
    print("Loading original dataset...")
    data = load_dataset()

    print("Creating first-red-after-rally features...")
    data = add_first_red_after_rally_features(data)

    required_columns = (
        FEATURE_COLUMNS
        + EXPERIMENT_FEATURES
        + [TARGET, PNL]
    )

    # Both models use exactly the same observations.
    valid = data.dropna(
        subset=required_columns
    ).copy()

    print("\nDATASET")
    print("-" * 55)
    print("Original observations:", len(data))
    print("Common valid observations:", len(valid))
    print("First-red-after-rally events:", int(
        valid["first_red_after_rally"].sum()
    ))
    print("First-red-after-rally event rate:", round(
        valid["first_red_after_rally"].mean(), 4
    ))

    train, validation, test = create_chronological_splits(
        valid
    )

    print("\nCHRONOLOGICAL SPLITS")
    print("-" * 55)
    print("Train:", len(train))
    print("Validation:", len(validation))
    print("Test:", len(test))

    print("\nFIRST-RED EVENT DIAGNOSTICS")
    print("-" * 55)

    for name, subset in [
        ("VALIDATION EVENTS", validation[
            validation["first_red_after_rally"] == 1
        ]),
        ("VALIDATION NON-EVENTS", validation[
            validation["first_red_after_rally"] == 0
        ]),
    ]:
        print(f"\n{name}")
        print("Observations:", len(subset))

        if len(subset) == 0:
            continue

        print("Profitable rate:", round(
            subset[PNL].gt(0).mean(), 4
        ))
        print("Average P&L:", round(
            subset[PNL].mean(), 4
        ))
        print("Total P&L:", round(
            subset[PNL].sum(), 4
        ))

    print("\nEXPERIMENT A: ORIGINAL BASELINE")
    evaluate_model(
        "BASELINE",
        train,
        validation,
        FEATURE_COLUMNS,
    )

    print("\nEXPERIMENT B: BASELINE + FIRST-RED-AFTER-RALLY FEATURES")
    evaluate_model(
        "FIRST-RED-AFTER-RALLY",
        train,
        validation,
        FEATURE_COLUMNS + EXPERIMENT_FEATURES,
    )

    print("\nExperiment completed.")
    print("The original dataset and model artifacts were not modified.")
    print("The test partition was not evaluated.")


if __name__ == "__main__":
    main()
