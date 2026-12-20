import math
import pandas as pd
from catboost import CatBoostClassifier

from scripts.train_xauusd_baseline import (
    FEATURE_COLUMNS,
    TARGET_COLUMNS,
    load_dataset,
    create_chronological_splits,
)
from scripts.compare_xauusd_catboost_gvz import (
    add_gvz_features,
    GVZ_FEATURES,
)

STARTING_EQUITY_EUR = 500.0
USD_TO_EUR = 0.85
CONTRACT_SIZE_OZ = 100
LEVERAGE = 500
COST_SCENARIOS = [0.00, 0.25, 0.50]

CONFIGS = {
    "Baseline": {
        "features": FEATURE_COLUMNS,
        "iterations": 148,
    },
    "GVZ": {
        "features": FEATURE_COLUMNS + GVZ_FEATURES,
        "iterations": 125,
    },
}


def make_model(iterations):
    return CatBoostClassifier(
        loss_function="Logloss",
        eval_metric="AUC",
        iterations=iterations,
        depth=5,
        learning_rate=0.03,
        l2_leaf_reg=5.0,
        random_seed=42,
        verbose=False,
        allow_writing_files=False,
        thread_count=-1,
    )


def select_non_overlapping_trades(
    test, probabilities, validation_cutoff
):
    candidates = test.loc[
        probabilities >= validation_cutoff
    ].copy()

    candidates["predicted_probability"] = probabilities[
        probabilities >= validation_cutoff
    ]

    candidates["exit_time"] = (
        candidates["short_exit_candle_start"]
        + pd.Timedelta(minutes=15)
    )

    candidates = candidates.sort_values("entry_time")

    accepted = []
    current_exit_time = None

    for _, trade in candidates.iterrows():
        if (
            current_exit_time is None
            or trade["entry_time"] >= current_exit_time
        ):
            accepted.append(trade)
            current_exit_time = trade["exit_time"]

    return pd.DataFrame(accepted).reset_index(drop=True), len(candidates)


def simulate_account(trades, extra_cost):
    equity = STARTING_EQUITY_EUR
    peak_equity = equity
    maximum_drawdown = 0.0
    completed = 0
    stop_reason = "All accepted trades completed"

    for _, trade in trades.iterrows():
        if equity <= 0:
            stop_reason = "Account equity depleted"
            break

        lot_size = max(
            0.01,
            math.floor(equity / 500.0) * 0.01,
        )
        ounces = lot_size * CONTRACT_SIZE_OZ

        notional_usd = trade["short_entry"] * ounces
        margin_eur = notional_usd / LEVERAGE * USD_TO_EUR

        if equity < margin_eur:
            stop_reason = "Insufficient equity for estimated margin"
            break

        gross_pnl_usd = trade["short_pnl"] * ounces
        extra_cost_usd = extra_cost * ounces
        net_pnl_eur = (
            gross_pnl_usd - extra_cost_usd
        ) * USD_TO_EUR

        equity += net_pnl_eur
        peak_equity = max(peak_equity, equity)
        maximum_drawdown = min(
            maximum_drawdown,
            equity - peak_equity,
        )
        completed += 1

    return {
        "trades_completed": completed,
        "ending_equity": equity,
        "net_profit": equity - STARTING_EQUITY_EUR,
        "maximum_drawdown": maximum_drawdown,
        "stop_reason": stop_reason,
    }


def main():
    print("Loading dataset...")
    data = add_gvz_features(load_dataset())

    train, validation, test = create_chronological_splits(data)
    target = TARGET_COLUMNS["short"]

    print("Train:", len(train))
    print("Validation:", len(validation))
    print("Test:", len(test))

    development = (
        pd.concat([train, validation])
        .sort_values("signal_time")
        .reset_index(drop=True)
    )

    for name, config in CONFIGS.items():
        features = config["features"]
        iterations = config["iterations"]

        print(f"\n{'=' * 50}")
        print(f"{name.upper()} ONE-POSITION BACKTEST")
        print("=" * 50)

        # First fit: derive a fixed selection threshold from validation.
        threshold_model = make_model(iterations)
        threshold_model.fit(train[features], train[target])

        validation_probabilities = threshold_model.predict_proba(
            validation[features]
        )[:, 1]

        cutoff = pd.Series(validation_probabilities).quantile(0.80)

        print("Validation probability cutoff:", round(cutoff, 6))

        # Second fit: final model uses train + validation only.
        final_model = make_model(iterations)
        final_model.fit(development[features], development[target])

        test_probabilities = final_model.predict_proba(
            test[features]
        )[:, 1]

        accepted, candidate_count = select_non_overlapping_trades(
            test, test_probabilities, cutoff
        )

        print("Test candidate signals:", candidate_count)
        print("Accepted non-overlapping trades:", len(accepted))
        print("Skipped overlapping signals:", candidate_count - len(accepted))

        if not accepted.empty:
            print("Accepted-trade profitable rate:",
                  round((accepted["short_pnl"] > 0).mean(), 4))
            print("Accepted-trade average P&L:",
                  round(accepted["short_pnl"].mean(), 4))
            print("Accepted-trade total P&L:",
                  round(accepted["short_pnl"].sum(), 4))

        for cost in COST_SCENARIOS:
            result = simulate_account(accepted, cost)

            print(f"\nAdditional cost: ${cost:.2f} per ounce")
            print("Completed trades:", result["trades_completed"])
            print("Ending equity: €{:.2f}".format(
                result["ending_equity"]
            ))
            print("Net profit/loss: €{:.2f}".format(
                result["net_profit"]
            ))
            print("Maximum drawdown: €{:.2f}".format(
                result["maximum_drawdown"]
            ))
            print("Stop reason:", result["stop_reason"])

    print("\nONE-POSITION COMPARISON COMPLETED.")
    print("Both models used validation-derived thresholds.")
    print("The test partition was never used for tuning.")


if __name__ == "__main__":
    main()
