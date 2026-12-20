
import joblib
import numpy as np
import pandas as pd

from scripts.train_xauusd_baseline import (
    load_dataset,
    create_chronological_splits,
)

MODEL_PATH = "artifacts/models/xauusd_short_logistic_regression_4r.joblib"
RANDOM_SIMULATIONS = 1000
SEED = 42
TOP_FRACTION = 0.20


def accept_non_overlapping_trades(trades):
    """Keep trades using one position at a time."""

    trades = trades.sort_values("entry_time").copy()

    accepted = []
    current_exit = None

    for _, trade in trades.iterrows():
        if current_exit is None or trade["entry_time"] >= current_exit:
            accepted.append(trade)
            current_exit = trade["exit_time"]

    return pd.DataFrame(accepted)


def main():
    data = load_dataset()
    _, validation, test = create_chronological_splits(data)

    artifact = joblib.load(MODEL_PATH)
    model = artifact["model"]
    features = artifact["features"]

    validation_probabilities = model.predict_proba(
        validation[features]
    )[:, 1]

    cutoff = np.quantile(
        validation_probabilities,
        1 - TOP_FRACTION,
    )

    test_probabilities = model.predict_proba(test[features])[:, 1]

    model_trades = test.loc[
        test_probabilities >= cutoff
    ].copy()

    model_trades["exit_time"] = (
        model_trades["short_exit_candle_start"]
        + pd.Timedelta(minutes=15)
    )

    model_accepted = accept_non_overlapping_trades(model_trades)

    model_total = model_accepted["short_pnl"].sum()
    model_count = len(model_accepted)

    rng = np.random.default_rng(SEED)
    random_results = []

    for simulation in range(RANDOM_SIMULATIONS):
        random_indices = rng.choice(
            len(test),
            size=len(model_trades),
            replace=False,
        )

        random_trades = test.iloc[random_indices].copy()

        random_trades["exit_time"] = (
            random_trades["short_exit_candle_start"]
            + pd.Timedelta(minutes=15)
        )

        random_accepted = accept_non_overlapping_trades(
            random_trades
        )

        random_results.append({
            "trade_count": len(random_accepted),
            "total_pnl": random_accepted["short_pnl"].sum(),
            "average_pnl": random_accepted["short_pnl"].mean(),
        })

    random_results = pd.DataFrame(random_results)

    print("\nMODEL VS RANDOM BENCHMARK")
    print("=" * 50)

    print(f"Model selected signals: {len(model_trades)}")
    print(f"Model accepted trades: {model_count}")
    print(f"Model total P&L: {model_total:.4f}")
    print(
        f"Model average P&L: "
        f"{model_accepted['short_pnl'].mean():.4f}"
    )

    print("\nRANDOM SELECTION RESULTS")
    print(f"Simulations: {RANDOM_SIMULATIONS}")
    print(
        f"Average accepted trades: "
        f"{random_results['trade_count'].mean():.2f}"
    )
    print(
        f"Average total P&L: "
        f"{random_results['total_pnl'].mean():.4f}"
    )
    print(
        f"Median total P&L: "
        f"{random_results['total_pnl'].median():.4f}"
    )
    
    print(f"95th percentile total P&L: {random_results['total_pnl'].quantile(0.95):.4f}")

    model_average = model_accepted["short_pnl"].mean()

    average_better = (
        random_results["average_pnl"] >= model_average
    ).mean()

    print("\nAVERAGE P&L PER ACCEPTED TRADE")
    print(f"Model: {model_average:.4f}")
    print(
        f"Random average: "
        f"{random_results['average_pnl'].mean():.4f}"
    )
    print(
        f"Random median: "
        f"{random_results['average_pnl'].median():.4f}"
    )
    print(
        f"Random 95th percentile: "
        f"{random_results['average_pnl'].quantile(0.95):.4f}"
    )
    print(
        f"Random simulations matching or beating model: "
        f"{average_better:.2%}"
    )

    better = (
        random_results["total_pnl"] >= model_total
    ).mean()

    print(
        f"\nRandom simulations matching or beating model: "
        f"{better:.2%}"
    )


if __name__ == "__main__":
    main()
