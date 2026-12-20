
import numpy as np
import pandas as pd

from arch import arch_model
from scipy.stats import spearmanr

from scripts.train_xauusd_baseline import (
    load_dataset,
    create_chronological_splits,
)


def main():
    print("STEP 1: Loading XAU/USD dataset...")

    data = load_dataset()

    train, validation, _ = create_chronological_splits(data)

    # Calculate M15 log returns in percentage units.
    # Returns are calculated across available observations,
    # including overnight and weekend price gaps.
    returns = np.log(data["close_bid"]).diff() * 100

    train_returns = returns.loc[train.index].dropna()

    print("Training returns:", len(train_returns))
    print("Validation observations:", len(validation))

    print("\nSTEP 2: Fitting GARCH(1,1)...")

    model = arch_model(
        train_returns,
        mean="Constant",
        vol="GARCH",
        p=1,
        q=1,
        dist="t",
        rescale=False,
    )

    result = model.fit(disp="off")

    parameters = result.params

    mu = parameters["mu"]
    omega = parameters["omega"]
    alpha = parameters["alpha[1]"]
    beta = parameters["beta[1]"]

    print("\nGARCH PARAMETERS")
    print("-" * 40)
    print("Mean:", round(mu, 6))
    print("Omega:", round(omega, 8))
    print("Alpha:", round(alpha, 6))
    print("Beta:", round(beta, 6))
    print("Alpha + Beta:", round(alpha + beta, 6))

    print("\nSTEP 3: Generating chronological validation forecasts...")

    # Initialize the recursion using the last training observation.
    previous_variance = result.conditional_volatility.iloc[-1] ** 2
    previous_residual = result.resid.iloc[-1]

    train_end_position = data.index.get_loc(train.index[-1])

    validation_positions = {
        data.index.get_loc(index)
        for index in validation.index
    }

    last_validation_position = max(validation_positions)

    forecasts = {}

    # Fixed GARCH parameters estimated on training data.
    # Actual returns update the volatility state one observation
    # at a time, without using future observations.
    for position in range(
        train_end_position + 1,
        last_validation_position + 1,
    ):
        current_variance = (
            omega
            + alpha * previous_residual ** 2
            + beta * previous_variance
        )

        current_return = returns.iloc[position]
        current_residual = current_return - mu

        # Forecast volatility for the next M15 observation.
        next_variance = (
            omega
            + alpha * current_residual ** 2
            + beta * current_variance
        )

        if position in validation_positions:
            forecasts[data.index[position]] = np.sqrt(next_variance)

        previous_variance = current_variance
        previous_residual = current_residual

    forecast_volatility = pd.Series(forecasts)

    print("Forecasts generated:", len(forecast_volatility))

    print("\nSTEP 4: Comparing with a constant-volatility baseline...")

    # A forecast made at candle close predicts the next candle's return.
    validation_positions_ordered = [
        data.index.get_loc(index)
        for index in validation.index
    ]

    forecast_indices = validation.index[:-1]

    realized_next_returns = pd.Series(
        [
            returns.iloc[position + 1]
            for position in validation_positions_ordered[:-1]
        ],
        index=forecast_indices,
    )

    forecast_volatility = forecast_volatility.loc[forecast_indices]

    valid = (
        forecast_volatility.notna()
        & realized_next_returns.notna()
        & (forecast_volatility > 0)
    )

    forecast_volatility = forecast_volatility.loc[valid]
    realized_next_returns = realized_next_returns.loc[valid]

    realized_squared = realized_next_returns ** 2
    forecast_variance = forecast_volatility ** 2

    baseline_variance = train_returns.var()

    # Lower QLIKE is better.
    garch_qlike = np.mean(
        np.log(forecast_variance)
        + realized_squared / forecast_variance
    )

    baseline_qlike = np.mean(
        np.log(baseline_variance)
        + realized_squared / baseline_variance
    )

    correlation = spearmanr(
        forecast_volatility,
        realized_next_returns.abs(),
    ).statistic

    print("\nVOLATILITY FORECAST RESULTS")
    print("-" * 40)
    print("Evaluated forecasts:", len(forecast_volatility))
    print("GARCH QLIKE:", round(garch_qlike, 6))
    print("Constant baseline QLIKE:", round(baseline_qlike, 6))
    print("Spearman correlation:", round(correlation, 6))

    if garch_qlike < baseline_qlike:
        print("\nGARCH outperformed the constant-volatility baseline.")
    else:
        print("\nGARCH did not outperform the constant-volatility baseline.")

    print("\nGARCH RESEARCH COMPLETED.")
    print("The test partition was not used.")
    print("No CatBoost features were changed.")


if __name__ == "__main__":
    main()
