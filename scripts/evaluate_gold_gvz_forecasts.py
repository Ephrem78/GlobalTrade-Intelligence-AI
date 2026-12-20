
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression


INPUT_PATH = Path(
    "data/processed/xauusd_gvz_5day_forecast.parquet"
)

INITIAL_TRAIN_SIZE = 46

FEATURE_SETS = {
    "Historical RV model": [
        "trailing_5d_rv_pct",
    ],
    "GVZ model": [
        "gvz_5d_equivalent_pct",
    ],
    "Combined model": [
        "gvz_5d_equivalent_pct",
        "trailing_5d_rv_pct",
    ],
}


def calculate_metrics(actual, predicted, mean_baseline):
    errors = actual - predicted

    mae = np.mean(np.abs(errors))
    rmse = np.sqrt(np.mean(np.square(errors)))

    baseline_sse = np.sum(
        np.square(actual - mean_baseline)
    )

    model_sse = np.sum(np.square(errors))

    oos_r2 = (
        1 - model_sse / baseline_sse
        if baseline_sse > 0
        else np.nan
    )

    return {
        "MAE": mae,
        "RMSE": rmse,
        "OOS_R2": oos_r2,
    }


def main():
    data = pd.read_parquet(INPUT_PATH)

    data["observation_date"] = pd.to_datetime(
        data["observation_date"]
    )

    data = data.sort_values(
        "observation_date"
    ).reset_index(drop=True)

    # Select forecast origins five sessions apart.
    # This prevents adjacent five-session targets from overlapping.
    data = data.iloc[::5].reset_index(drop=True)

    required_columns = [
        "GVZCLS",
        "gvz_5d_equivalent_pct",
        "trailing_5d_rv_pct",
        "forward_5d_rv_pct",
    ]

    data = data.dropna(
        subset=required_columns
    ).reset_index(drop=True)

    if len(data) <= INITIAL_TRAIN_SIZE:
        raise ValueError(
            "Not enough observations for walk-forward evaluation."
        )

    predictions = {
        "Persistence": [],
        **{name: [] for name in FEATURE_SETS},
    }

    actual_values = []
    expanding_mean_predictions = []
    forecast_dates = []

    for test_index in range(
        INITIAL_TRAIN_SIZE,
        len(data),
    ):
        train = data.iloc[:test_index]
        test = data.iloc[[test_index]]

        actual = test["forward_5d_rv_pct"].iloc[0]

        actual_values.append(actual)
        forecast_dates.append(
            test["observation_date"].iloc[0]
        )

        # Expanding historical mean benchmark.
        expanding_mean_predictions.append(
            train["forward_5d_rv_pct"].mean()
        )

        # Simple persistence benchmark.
        predictions["Persistence"].append(
            test["trailing_5d_rv_pct"].iloc[0]
        )

        # Fit each model using past observations only.
        for model_name, features in FEATURE_SETS.items():
            model = LinearRegression()

            model.fit(
                train[features],
                train["forward_5d_rv_pct"],
            )

            prediction = model.predict(
                test[features]
            )[0]

            predictions[model_name].append(
                prediction
            )

    actual = np.asarray(actual_values)
    mean_baseline = np.asarray(
        expanding_mean_predictions
    )

    print("GOLD VOLATILITY WALK-FORWARD EVALUATION")
    print("Total non-overlapping observations:", len(data))
    print("Initial training observations:", INITIAL_TRAIN_SIZE)
    print("Out-of-sample forecasts:", len(actual))
    print("First forecast date:", forecast_dates[0])
    print("Last forecast date:", forecast_dates[-1])

    print("\nOUT-OF-SAMPLE RESULTS")

    results = []

    for model_name, predicted_values in predictions.items():
        predicted = np.asarray(predicted_values)

        metrics = calculate_metrics(
            actual,
            predicted,
            mean_baseline,
        )

        results.append({
            "Model": model_name,
            **metrics,
        })

    result_table = pd.DataFrame(results)

    print(
        result_table.to_string(
            index=False,
            float_format=lambda x: f"{x:.4f}",
        )
    )


    print("\nHALF-PERIOD STABILITY")
    midpoint = len(actual) // 2
    periods = {
        "First half": slice(0, midpoint),
        "Second half": slice(midpoint, len(actual)),
    }

    for period_name, period_slice in periods.items():
        period_actual = actual[period_slice]
        period_baseline = mean_baseline[period_slice]

        print(f"\n{period_name}")
        print("Forecast count:", len(period_actual))

        for model_name in predictions:
            period_predictions = np.asarray(
                predictions[model_name]
            )[period_slice]

            metrics = calculate_metrics(
                period_actual,
                period_predictions,
                period_baseline,
            )

            print(
                f"{model_name}: "
                f"MAE={metrics['MAE']:.4f}, "
                f"RMSE={metrics['RMSE']:.4f}, "
                f"OOS_R2={metrics['OOS_R2']:.4f}"
            )

    print("\nGVZ MODEL: LARGEST FORECAST ERRORS")
    gvz_predictions = np.asarray(predictions["GVZ model"])
    gvz_errors = np.abs(actual - gvz_predictions)
    top_indices = np.argsort(gvz_errors)[-5:][::-1]

    total_squared_error = np.sum((actual - gvz_predictions) ** 2)
    top_five_squared_error = np.sum(
        (actual[top_indices] - gvz_predictions[top_indices]) ** 2
    )

    print("Top five dates and absolute errors:")
    for index in top_indices:
        print(
            forecast_dates[index],
            f"Actual={actual[index]:.4f}",
            f"Predicted={gvz_predictions[index]:.4f}",
            f"Absolute error={gvz_errors[index]:.4f}",
        )

    print(
        "Top five share of total squared error:",
        f"{top_five_squared_error / total_squared_error:.2%}",
    )


    print("\nMODEL PERFORMANCE ON THE FIVE HARDEST GVZ FORECASTS")
    hard_indices = set(top_indices.tolist())

    for model_name, predicted_values in predictions.items():
        predicted = np.asarray(predicted_values)
        errors = actual - predicted

        hard_mask = np.array([
            index in hard_indices
            for index in range(len(actual))
        ])
        normal_mask = ~hard_mask

        print(f"\n{model_name}")
        print(
            "Five difficult observations RMSE:",
            f"{np.sqrt(np.mean(errors[hard_mask] ** 2)):.4f}",
        )
        print(
            "Remaining observations RMSE:",
            f"{np.sqrt(np.mean(errors[normal_mask] ** 2)):.4f}",
        )


if __name__ == "__main__":
    main()
