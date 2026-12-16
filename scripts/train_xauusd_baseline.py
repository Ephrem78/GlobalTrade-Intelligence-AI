from pathlib import Path
import joblib
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import (
    balanced_accuracy_score,
    brier_score_loss,
    confusion_matrix,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = PROJECT_ROOT / "data" / "processed" / "xauusd_m15_dataset_4r.parquet"
MODEL_DIR = PROJECT_ROOT / "artifacts" / "models"

RAW_FEATURE_COLUMNS = [
    "open_bid",
    "high_bid",
    "low_bid",
    "close_bid",
    "open_ask",
    "close_ask",
    "log_return",
    "momentum_4",
    "atr_14",
]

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

TARGET_COLUMNS = {
    "long": "long_profitable",
    "short": "short_profitable",
}

def add_model_features(data):
    """Create scale-independent features for the ML models."""

    data = data.copy()

    atr = data["atr_14"]

    data["candle_body_atr"] = (
        data["close_bid"] - data["open_bid"]
    ) / atr

    data["candle_range_atr"] = (
        data["high_bid"] - data["low_bid"]
    ) / atr

    data["upper_wick_atr"] = (
        data["high_bid"]
        - data[["open_bid", "close_bid"]].max(axis=1)
    ) / atr

    data["lower_wick_atr"] = (
        data[["open_bid", "close_bid"]].min(axis=1)
        - data["low_bid"]
    ) / atr

    data["atr_percentage"] = atr / data["close_bid"]

    # Compare current volatility with the previous 32 observations.
    # Shift by one candle to prevent using current ATR in its own comparison.
    historical_atr = atr.shift(1)

    data["atr_regime"] = historical_atr.rolling(
        window=32,
        min_periods=32,
    ).rank(pct=True)

    data["spread_atr"] = (
        data["close_ask"] - data["close_bid"]
    ) / atr

    if data[
        [column for column in FEATURE_COLUMNS if column != "atr_regime"]
    ].isna().any().any():
        raise ValueError("Missing values in engineered features.")

    return data

def load_dataset():
    """Load and validate the prepared feature and label dataset."""

    data = pd.read_parquet(DATA_PATH)

    required_columns = (
        [
            "signal_time",
            "long_exit_candle_start",
            "short_exit_candle_start",
            "time_diff"
        ]
        + RAW_FEATURE_COLUMNS
        + list(TARGET_COLUMNS.values())
    )

    missing_columns = [
        column for column in required_columns
        if column not in data.columns
    ]

    if missing_columns:
        raise ValueError(f"Missing required columns: {missing_columns}")

    if data.empty:
        raise ValueError("The training dataset is empty.")

    if data["signal_time"].duplicated().any():
        raise ValueError("Duplicate signal timestamps found.")

    if not data["signal_time"].is_monotonic_increasing:
        raise ValueError("Dataset is not chronological.")

    data = add_model_features(data)

    data = data.dropna(subset=["atr_regime"]).copy()

    if data[FEATURE_COLUMNS].isna().any().any():
        raise ValueError("Missing values found in model features.")

    return data


def create_chronological_splits(data):
    """Create chronological partitions and purge overlapping label windows."""

    train_end = int(len(data) * 0.70)
    validation_end = int(len(data) * 0.85)

    train = data.iloc[:train_end].copy()
    validation = data.iloc[train_end:validation_end].copy()
    test = data.iloc[validation_end:].copy()

    validation_start = validation["signal_time"].iloc[0]
    test_start = test["signal_time"].iloc[0]

    train_label_end = train[
        ["long_exit_candle_start", "short_exit_candle_start"]
    ].max(axis=1)

    validation_label_end = validation[
        ["long_exit_candle_start", "short_exit_candle_start"]
    ].max(axis=1)

    train = train.loc[train_label_end < validation_start].copy()
    validation = validation.loc[
        validation_label_end < test_start
    ].copy()

    if train.empty or validation.empty or test.empty:
        raise ValueError("A chronological partition is empty.")

    if not (
        train["signal_time"].max()
        < validation["signal_time"].min()
        < test["signal_time"].min()
    ):
        raise ValueError("Chronological partition order is invalid.")

    return train, validation, test


def train_and_evaluate(train, validation, model_name, target_column):
    """Train one classifier and evaluate it on validation data."""

    X_train = train[FEATURE_COLUMNS]
    y_train = train[target_column]

    X_validation = validation[FEATURE_COLUMNS]
    y_validation = validation[target_column]

    if model_name.startswith("tree_"):
        model = HistGradientBoostingClassifier(
            max_iter=100,
            learning_rate=0.1,
            max_leaf_nodes=15,
            l2_regularization=1.0,
            random_state=42,
        )
    else:
        model = make_pipeline(
            StandardScaler(),
            LogisticRegression(max_iter=2000),
        )

    model.fit(X_train, y_train)

    predictions = model.predict(X_validation)
    probabilities = model.predict_proba(X_validation)[:, 1]

    if target_column == TARGET_COLUMNS["short"]:
        print("\nSHORT TRADE P&L ANALYSIS")

        validation_pnl = validation["short_pnl"]

        ranked_indices = probabilities.argsort()[::-1]

        for fraction in (0.10, 0.20):
            selected_count = max(1, int(len(validation) * fraction))
            selected_indices = ranked_indices[:selected_count]

            selected_pnl = validation_pnl.iloc[selected_indices]

            print(f"\nTop {fraction:.0%} predictions")
            print("Selected trades:", len(selected_pnl))
            print("Profitable rate:", round(
                (selected_pnl > 0).mean(), 4
            ))
            print("Average P&L:", round(selected_pnl.mean(), 4))
            print("Total P&L:", round(selected_pnl.sum(), 4))

        print("\nAll validation short trades")
        print("Average P&L:", round(validation_pnl.mean(), 4))
        print("Total P&L:", round(validation_pnl.sum(), 4))

    print(f"\n{model_name.upper()} MODEL")
    print("-" * 45)
    print("Training observations:", len(X_train))
    print("Validation observations:", len(X_validation))
    print("Training profitable rate:", round(y_train.mean(), 4))
    print("Validation profitable rate:", round(y_validation.mean(), 4))
    print("Balanced accuracy:", round(
        balanced_accuracy_score(y_validation, predictions), 4
    ))
    print("Precision:", round(
        precision_score(y_validation, predictions, zero_division=0), 4
    ))
    print("Recall:", round(
        recall_score(y_validation, predictions, zero_division=0), 4
    ))
    print("ROC-AUC:", round(
        roc_auc_score(y_validation, probabilities), 4
    ))
    print("Brier score:", round(
        brier_score_loss(y_validation, probabilities), 4
    ))
    print("Confusion matrix:")
    print(confusion_matrix(y_validation, predictions))

    ranked_indices = probabilities.argsort()[::-1]

    print("\nPROBABILITY RANKING ANALYSIS")

    for fraction in (0.10, 0.20):
        selected_count = max(1, int(len(validation) * fraction))
        selected_indices = ranked_indices[:selected_count]

        selected_rate = y_validation.iloc[selected_indices].mean()

        print(
            f"Top {fraction:.0%}: "
            f"{selected_count} observations, "
            f"profitable rate = {selected_rate:.4f}"
        )

    return model

def main():
    print("STEP 1: Loading prepared dataset...")
    data = load_dataset()
    print("Dataset shape:", data.shape)

    print("\nSTEP 2: Creating chronological partitions...")
    train, validation, test = create_chronological_splits(data)

    print("Training rows:", len(train))
    print("Validation rows:", len(validation))
    print("Test rows:", len(test))
    print("Training period:", train["signal_time"].min(), "to", train["signal_time"].max())
    print("Validation period:", validation["signal_time"].min(), "to", validation["signal_time"].max())
    print("Test period:", test["signal_time"].min(), "to", test["signal_time"].max())

    print("\nSTEP 3: Training Long model...")
    long_model = train_and_evaluate(
        train,
        validation,
        "long",
        TARGET_COLUMNS["long"],
    )

    print("\nSTEP 4: Training Short model...")
    short_model = train_and_evaluate(
        train,
        validation,
        "short",
        TARGET_COLUMNS["short"],
    )

    print("\nSTEP 5: Final short-model test evaluation...")

    validation_probabilities = short_model.predict_proba(
        validation[FEATURE_COLUMNS]
    )[:, 1]

    short_probability_cutoff = pd.Series(
        validation_probabilities
    ).quantile(0.80)

    test_probabilities = short_model.predict_proba(
        test[FEATURE_COLUMNS]
    )[:, 1]

    selected_test = test.loc[
        test_probabilities >= short_probability_cutoff
    ].copy()

    if selected_test.empty:
        raise ValueError("No short trades selected in the test period.")

    selected_test["short_probability"] = test_probabilities[
        test_probabilities >= short_probability_cutoff
    ]

    cumulative_pnl = selected_test["short_pnl"].cumsum()
    running_peak = cumulative_pnl.cummax().clip(lower=0)
    drawdown = cumulative_pnl - running_peak

    print("\nFINAL SHORT MODEL TEST RESULTS")
    print("Validation probability cutoff:", round(
        short_probability_cutoff, 6
    ))
    print("Selected test trades:", len(selected_test))
    print("Test selection rate:", round(
        len(selected_test) / len(test), 4
    ))
    print("Profitable rate:", round(
        (selected_test["short_pnl"] > 0).mean(), 4
    ))
    print("Average P&L:", round(
        selected_test["short_pnl"].mean(), 4
    ))
    print("Total P&L:", round(
        selected_test["short_pnl"].sum(), 4
    ))
    print("Maximum sequence drawdown:", round(
        drawdown.min(), 4
    ))

    print("\nEXECUTION COST SENSITIVITY")

    for extra_cost in (0.0, 0.25, 0.50, 0.75, 1.00):
        net_pnl = selected_test["short_pnl"] - extra_cost

        print(f"\nExtra cost per trade: {extra_cost:.2f}")
        print("Average net P&L:", round(net_pnl.mean(), 4))
        print("Total net P&L:", round(net_pnl.sum(), 4))
        print("Profitable rate:", round((net_pnl > 0).mean(), 4))


    print("\nSTEP 6: Training Long tree-based model...")
    long_tree_model = train_and_evaluate(
        train,
        validation,
        "tree_long",
        TARGET_COLUMNS["long"],
    )

    print("\nSTEP 7: Training Short tree-based model...")
    short_tree_model = train_and_evaluate(
        train,
        validation,
        "tree_short",
        TARGET_COLUMNS["short"],
    )

    print("\nSTEP 8: Saving fitted models...")
    MODEL_DIR.mkdir(parents=True, exist_ok=True)

    joblib.dump(
        {
            "model": long_model,
            "features": FEATURE_COLUMNS,
            "target": TARGET_COLUMNS["long"],
        },
        MODEL_DIR / "xauusd_long_logistic_regression_4r.joblib",
    )

    joblib.dump(
        {
            "model": short_model,
            "features": FEATURE_COLUMNS,
            "target": TARGET_COLUMNS["short"],
        },
        MODEL_DIR / "xauusd_short_logistic_regression_4r.joblib",
    )

    joblib.dump(
        {
            "model": long_tree_model,
            "features": FEATURE_COLUMNS,
            "target": TARGET_COLUMNS["long"],
        },
        MODEL_DIR / "xauusd_long_hist_gradient_boosting_4r.joblib",
    )

    joblib.dump(
        {
            "model": short_tree_model,
            "features": FEATURE_COLUMNS,
            "target": TARGET_COLUMNS["short"],
        },
        MODEL_DIR / "xauusd_short_hist_gradient_boosting_4r.joblib",
    )


    print("Long Logistic Regression model saved.")
    print("Short Logistic Regression model saved.")
    print("Long tree-based model saved.")
    print("Short tree-based model saved.")
    print("\nMODEL EXPERIMENTS COMPLETED.")
    print("The test partition was not used for training or evaluation.")


if __name__ == "__main__":
    main()
