import pandas as pd

INPUT = "data/processed/xauusd_final_test_executed_trades.csv"
OUTPUT = "data/processed/xauusd_vantage_stp_slippage_stress.csv"

SCENARIOS = {
    "Base": 0.00,
    "Mild": 0.01,
    "Moderate": 0.02,
    "High": 0.05,
    "Severe": 0.10,
}

trades = pd.read_csv(INPUT, parse_dates=["entry_time"])

results = []

for model, group in trades.groupby("model"):
    group = group.sort_values("entry_time").reset_index(drop=True)

    original_pnl = group["pnl"].astype(float)

    for scenario, slippage in SCENARIOS.items():
        adjusted_pnl = original_pnl - (2 * slippage)

        gross_profit = adjusted_pnl[adjusted_pnl > 0].sum()
        gross_loss = abs(adjusted_pnl[adjusted_pnl < 0].sum())

        profit_factor = (
            gross_profit / gross_loss
            if gross_loss > 0
            else float("inf")
        )

        equity = pd.concat(
            [
                pd.Series([0.0]),
                adjusted_pnl.cumsum().reset_index(drop=True),
            ],
            ignore_index=True,
        )

        drawdown = equity - equity.cummax()

        losing_streak = 0
        maximum_losing_streak = 0

        for value in adjusted_pnl:
            if value < 0:
                losing_streak += 1
                maximum_losing_streak = max(
                    maximum_losing_streak,
                    losing_streak,
                )
            else:
                losing_streak = 0

        results.append({
            "model": model,
            "scenario": scenario,
            "slippage_per_side_usd_per_oz": slippage,
            "additional_cost_per_trade_usd_per_oz": 2 * slippage,
            "trade_count": len(group),
            "win_rate": (adjusted_pnl > 0).mean(),
            "average_pnl_usd_per_oz": adjusted_pnl.mean(),
            "net_pnl_usd_per_oz": adjusted_pnl.sum(),
            "profit_factor": profit_factor,
            "maximum_drawdown_usd_per_oz": drawdown.min(),
            "maximum_losing_streak": maximum_losing_streak,
            "equivalent_cost_per_1_lot_usd": (
                2 * slippage * 100
            ),
        })

report = pd.DataFrame(results)

report.to_csv(OUTPUT, index=False)

for model in report["model"].unique():
    print(f"\n{model}")
    print("=" * 105)

    selected = report[report["model"] == model]

    print(
        selected[
            [
                "scenario",
                "win_rate",
                "average_pnl_usd_per_oz",
                "net_pnl_usd_per_oz",
                "profit_factor",
                "maximum_drawdown_usd_per_oz",
                "maximum_losing_streak",
                "equivalent_cost_per_1_lot_usd",
            ]
        ].to_string(index=False, float_format=lambda x: f"{x:.4f}")
    )

print("\nSaved:", OUTPUT)
print("Original executed-trades file was not modified.")
