import pandas as pd
from catboost import CatBoostClassifier
from sklearn.metrics import roc_auc_score, brier_score_loss

from scripts.train_xauusd_baseline import (
    FEATURE_COLUMNS,
    TARGET_COLUMNS,
    load_dataset,
    create_chronological_splits,
)

ICT_SMC_FEATURES = [
    "sweep_previous_high",
    "sweep_previous_low",
    "break_previous_high",
    "break_previous_low",
    "bearish_fvg_atr",
    "bullish_fvg_atr",
    "bearish_displacement_atr",
    "bullish_displacement_atr",
]


def add_ict_smc_features(data):
    data = data.copy()

    previous_high = (
        data["high_bid"]
        .rolling(20, min_periods=20)
        .max()
        .shift(1)
    )
    previous_low = (
        data["low_bid"]
        .rolling(20, min_periods=20)
        .min()
        .shift(1)
    )

    atr = data["atr_14"]

    data["sweep_previous_high"] = (
        (data["high_bid"] > previous_high)
        & (data["close_bid"] < previous_high)
    ).astype(float)

    data["sweep_previous_low"] = (
        (data["low_bid"] < previous_low)
        & (data["close_bid"] > previous_low)
    ).astype(float)

    data["break_previous_high"] = (
        data["close_bid"] > previous_high
    ).astype(float)

    data["break_previous_low"] = (
        data["close_bid"] < previous_low
    ).astype(float)

    # Missing historical range must remain missing, not become zero.
    unavailable = previous_high.isna() | previous_low.isna()
    data.loc[unavailable, [
        "sweep_previous_high",
        "sweep_previous_low",
        "break_previous_high",
        "break_previous_low",
    ]] = float("nan")

    data["bearish_fvg_atr"] = (
        (data["low_bid"].shift(2) - data["high_bid"]) / atr
    ).clip(lower=0)

    data["bullish_fvg_atr"] = (
        (data["low_bid"] - data["high_bid"].shift(2)) / atr
    ).clip(lower=0)

    data["bearish_displacement_atr"] = (
        (data["open_bid"] - data["close_bid"]) / atr
    ).clip(lower=0)

    data["bullish_displacement_atr"] = (
        (data["close_bid"] - data["open_bid"]) / atr
    ).clip(lower=0)

    return data


def train_and_evaluate(train, validation, features, target):
    model = CatBoostClassifier(
        loss_function="Logloss",
        eval_metric="AUC",
        iterations=148,
        depth=5,
        learning_rate=0.03,
        l2_leaf_reg=5.0,
        random_seed=42,
        verbose=False,
        allow_writing_files=False,
        thread_count=-1,
    )

    # Train for exactly 148 iterations.
    # No early stopping and no validation-based model selection.
    model.fit(
        train[features],
        train[target],
        verbose=False,
    )

    probabilities = model.predict_proba(validation[features])[:, 1]

    print("Iterations trained:", 148)
    print("ROC-AUC:", round(
        roc_auc_score(validation[target], probabilities), 4
    ))
    print("Brier score:", round(
        brier_score_loss(validation[target], probabilities), 4
    ))

    for fraction in (0.10, 0.20):
        count = max(1, int(len(validation) * fraction))
        indices = probabilities.argsort()[::-1][:count]
        pnl = validation["short_pnl"].iloc[indices]

        print(f"Top {fraction:.0%}:")
        print("  Selected:", len(pnl))
        print("  Profitable rate:", round((pnl > 0).mean(), 4))
        print("  Average P&L:", round(pnl.mean(), 4))
        print("  Total P&L:", round(pnl.sum(), 4))


def main():
    print("Loading original dataset...")
    data = load_dataset()

    print("Creating ICT/SMC features...")
    data = add_ict_smc_features(data)

    # Both models must use exactly the same observations.
    data = data.dropna(subset=ICT_SMC_FEATURES).copy()
    data = data.sort_values("signal_time").reset_index(drop=True)

    print("Common observations:", len(data))

    train, validation, _ = create_chronological_splits(data)
    target = TARGET_COLUMNS["short"]

    print("Training observations:", len(train))
    print("Validation observations:", len(validation))

    print("\nA: ORIGINAL NINE FEATURES")
    print("-" * 40)
    train_and_evaluate(
        train, validation, FEATURE_COLUMNS, target
    )

    print("\nB: ORIGINAL NINE + ICT/SMC FEATURES")
    print("-" * 40)
    train_and_evaluate(
        train,
        validation,
        FEATURE_COLUMNS + ICT_SMC_FEATURES,
        target,
    )

    print("\nICT/SMC A/B EXPERIMENT COMPLETED.")
    print("Both models used identical observations and partitions.")
    print("The test partition was not used.")
    print("No original artifacts were overwritten.")


if __name__ == "__main__":
    main()
