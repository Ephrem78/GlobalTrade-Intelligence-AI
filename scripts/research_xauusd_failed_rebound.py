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
    "rebound_return_4",
    "resistance_distance_atr",
    "resistance_approach",
    "failed_rebound",
    "close_location",
]


def add_failed_rebound_features(data):
    data = data.copy()

    # Resistance uses only the previous 20 candles.
    previous_high = (
        data["high_bid"]
        .rolling(window=20, min_periods=20)
        .max()
        .shift(1)
    )

    atr = data["atr_14"]

    # Do not calculate rebound momentum across session gaps.
    session_id = (
        data["signal_time"]
        .diff()
        .ne(pd.Timedelta(minutes=15))
        .cumsum()
    )

    data["rebound_return_4"] = (
        data.groupby(session_id)["close_bid"]
        .pct_change(periods=4)
    )

    # Distance from the current close to previous resistance.
    data["resistance_distance_atr"] = (
        (previous_high - data["close_bid"]) / atr
    )

    # Price comes within 0.5 ATR of previous resistance.
    data["resistance_approach"] = (
        data["high_bid"] >= previous_high - 0.5 * atr
    ).astype("int8")

    # Positive preceding rebound, resistance approach,
    # and rejection below the previous resistance.
    data["failed_rebound"] = (
        (data["rebound_return_4"] > 0)
        & (data["high_bid"] >= previous_high - 0.5 * atr)
        & (data["close_bid"] < previous_high)
    ).astype("int8")

    # 0 means close at candle low; 1 means close at candle high.
    candle_range = data["high_bid"] - data["low_bid"]

    data["close_location"] = (
        (data["close_bid"] - data["low_bid"])
        / candle_range.replace(0, np.nan)
    )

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

    print("Creating failed-rebound features...")
    data = add_failed_rebound_features(data)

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
    print("Failed-rebound events:", int(
        valid["failed_rebound"].sum()
    ))
    print("Failed-rebound event rate:", round(
        valid["failed_rebound"].mean(), 4
    ))

    train, validation, test = create_chronological_splits(
        valid
    )

    print("\nCHRONOLOGICAL SPLITS")
    print("-" * 55)
    print("Train:", len(train))
    print("Validation:", len(validation))
    print("Test:", len(test))

    print("\nEXPERIMENT A: ORIGINAL BASELINE")
    evaluate_model(
        "BASELINE",
        train,
        validation,
        FEATURE_COLUMNS,
    )

    print("\nEXPERIMENT B: BASELINE + FAILED-REBOUND FEATURES")
    evaluate_model(
        "FAILED-REBOUND",
        train,
        validation,
        FEATURE_COLUMNS + EXPERIMENT_FEATURES,
    )

    print("\nExperiment completed.")
    print("The original dataset and model artifacts were not modified.")
    print("The test partition was not evaluated.")


if __name__ == "__main__":
    main()
