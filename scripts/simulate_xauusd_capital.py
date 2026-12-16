import math
import joblib
import pandas as pd

from scripts.train_xauusd_baseline import (
    load_dataset,
    create_chronological_splits,
)

# --------------------------------------------------
# 1. SIMULATION ASSUMPTIONS
# --------------------------------------------------

STARTING_EQUITY_EUR = 500.0
USD_TO_EUR = 0.85
CONTRACT_SIZE_OZ = 100
LEVERAGE = 500

# Additional round-trip cost per ounce, in USD.
COST_SCENARIOS = [0.00, 0.25, 0.50]

MODEL_PATH = (
    "artifacts/models/"
    "xauusd_short_logistic_regression_4r.joblib"
)

# --------------------------------------------------
# 2. LOAD THE EXISTING DATA AND MODEL
# --------------------------------------------------

data = load_dataset()

train, validation, test = create_chronological_splits(data)

artifact = joblib.load(MODEL_PATH)
model = artifact["model"]
features = artifact["features"]

# --------------------------------------------------
# 3. FIX THE TRADE SELECTION THRESHOLD
# --------------------------------------------------

validation_probabilities = model.predict_proba(
    validation[features]
)[:, 1]

# Select the top 20% of validation probabilities.
probability_cutoff = pd.Series(
    validation_probabilities
).quantile(0.80)

test_probabilities = model.predict_proba(
    test[features]
)[:, 1]

test_candidates = test.loc[
    test_probabilities >= probability_cutoff
].copy()

test_candidates["predicted_probability"] = (
    test_probabilities[
        test_probabilities >= probability_cutoff
    ]
)

# --------------------------------------------------
# 4. RECONSTRUCT NON-OVERLAPPING TRADES
# --------------------------------------------------

test_candidates["exit_time"] = (
    test_candidates["short_exit_candle_start"]
    + pd.Timedelta(minutes=15)
)

test_candidates = test_candidates.sort_values(
    "entry_time"
)

accepted_trades = []
current_exit_time = None

for _, trade in test_candidates.iterrows():

    if (
        current_exit_time is None
        or trade["entry_time"] >= current_exit_time
    ):
        accepted_trades.append(trade)
        current_exit_time = trade["exit_time"]

accepted = pd.DataFrame(accepted_trades).reset_index(drop=True)

print("\nTRADE SELECTION")
print("------------------------------")
print(f"Available signals: {len(test_candidates)}")
print(f"Accepted trades: {len(accepted)}")
print(f"Skipped overlapping signals: "
      f"{len(test_candidates) - len(accepted)}")

# --------------------------------------------------
# 5. SIMULATE EQUITY AND DYNAMIC LOT SIZING
# --------------------------------------------------

def simulate_account(extra_cost_per_ounce):

    equity = STARTING_EQUITY_EUR
    peak_equity = equity
    maximum_drawdown = 0.0

    records = []
    stop_reason = "All accepted trades completed"

    for trade_number, trade in accepted.iterrows():

        if equity <= 0:
            stop_reason = "Account equity depleted"
            break

        # Increase size by 0.01 lot for each €50
        # of current equity. Keep the 0.01 minimum
        # while the account remains above zero.
        lot_size = max(
            0.01,
            math.floor(equity / 500.0) * 0.01,
        )

        ounces = lot_size * CONTRACT_SIZE_OZ

        # Approximate required margin in EUR.
        notional_usd = trade["short_entry"] * ounces
        margin_eur = (
            notional_usd / LEVERAGE
        ) * USD_TO_EUR

        if equity < margin_eur:
            stop_reason = "Insufficient equity for estimated margin"
            break

        # short_pnl is the price-unit P&L for one ounce.
        gross_pnl_usd = trade["short_pnl"] * ounces

        # Apply additional cost per ounce.
        extra_cost_usd = extra_cost_per_ounce * ounces

        net_pnl_usd = gross_pnl_usd - extra_cost_usd
        net_pnl_eur = net_pnl_usd * USD_TO_EUR

        starting_trade_equity = equity
        equity += net_pnl_eur

        peak_equity = max(peak_equity, equity)

        drawdown = equity - peak_equity
        maximum_drawdown = min(
            maximum_drawdown,
            drawdown,
        )

        records.append({
            "trade_number": trade_number + 1,
            "entry_time": trade["entry_time"],
            "exit_time": trade["exit_time"],
            "starting_equity_eur": starting_trade_equity,
            "lot_size": lot_size,
            "ounces": ounces,
            "margin_eur": margin_eur,
            "gross_pnl_usd": gross_pnl_usd,
            "extra_cost_usd": extra_cost_usd,
            "net_pnl_eur": net_pnl_eur,
            "ending_equity_eur": equity,
            "drawdown_eur": drawdown,
        })

        if equity <= 0:
            stop_reason = "Account equity depleted"
            break

    results = pd.DataFrame(records)

    return {
        "results": results,
        "starting_equity": STARTING_EQUITY_EUR,
        "ending_equity": equity,
        "net_profit": equity - STARTING_EQUITY_EUR,
        "maximum_drawdown": maximum_drawdown,
        "trades_completed": len(results),
        "stop_reason": stop_reason,
    }

# --------------------------------------------------
# 6. COMPARE EXECUTION-COST SCENARIOS
# --------------------------------------------------

summaries = []

for cost in COST_SCENARIOS:

    simulation = simulate_account(cost)
    results = simulation["results"]

    summaries.append({
        "extra_cost_usd_per_oz": cost,
        "trades_completed": simulation["trades_completed"],
        "starting_equity_eur": simulation["starting_equity"],
        "ending_equity_eur": simulation["ending_equity"],
        "net_profit_eur": simulation["net_profit"],
        "maximum_drawdown_eur": simulation["maximum_drawdown"],
        "stop_reason": simulation["stop_reason"],
    })

    print("\n======================================")
    print(f"EXTRA COST: ${cost:.2f} PER OUNCE")
    print("======================================")
    print(f"Trades completed: "
          f"{simulation['trades_completed']}")
    print(f"Starting equity: "
          f"€{simulation['starting_equity']:.2f}")
    print(f"Ending equity: "
          f"€{simulation['ending_equity']:.2f}")
    print(f"Net profit/loss: "
          f"€{simulation['net_profit']:.2f}")
    print(f"Maximum drawdown: "
          f"€{simulation['maximum_drawdown']:.2f}")
    print(f"Stop reason: {simulation['stop_reason']}")

    if not results.empty:
        print("\nLOT-SIZE DISTRIBUTION")
        print(results["lot_size"].value_counts().sort_index())

        if cost == COST_SCENARIOS[0]:
            results.to_csv(
                "data/processed/"
                "xauusd_capital_simulation_no_extra_cost.csv",
                index=False,
            )

# --------------------------------------------------
# 7. SAVE AND DISPLAY COMPARISON
# --------------------------------------------------

summary = pd.DataFrame(summaries)

summary.to_csv(
    "data/processed/xauusd_capital_simulation_summary.csv",
    index=False,
)

print("\n\nFINAL SCENARIO COMPARISON")
print(summary.to_string(index=False))
print("\nSimulation files saved in data/processed/")
