
from pathlib import Path

import numpy as np
import pandas as pd


INPUT_PATH = Path(
    "data/processed/xauusd_gvz_daily_aligned.parquet"
)

OUTPUT_PATH = Path(
    "data/processed/xauusd_gvz_5day_forecast.parquet"
)

MIN_VALID_RETURNS = 1000
HORIZON = 5


def main():
    data = pd.read_parquet(INPUT_PATH)

    data["observation_date"] = pd.to_datetime(
        data["observation_date"]
    )

    data = data.sort_values(
        "observation_date"
    ).reset_index(drop=True)

    # Mark days with sufficient intraday coverage.
    data["coverage_ok"] = (
        data["valid_1m_returns"] >= MIN_VALID_RETURNS
    )

    # Historical five-session realized variance,
    # including the current observation date.
    data["trailing_5d_variance"] = (
        data["realized_variance"]
        .rolling(HORIZON)
        .sum()
        .shift(1)
    )

    # Future five-session realized variance.
    future_variance = sum(
        data["realized_variance"].shift(-step)
        for step in range(1, HORIZON + 1)
    )

    data["forward_5d_variance"] = future_variance

    # Require complete coverage in both five-session windows.
    data["trailing_coverage_ok"] = (
        data["coverage_ok"]
        .rolling(HORIZON)
        .sum()
        .eq(HORIZON)
    )

    future_coverage_count = pd.Series(
        0,
        index=data.index,
        dtype="int8",
    )

    for step in range(1, HORIZON + 1):
        future_coverage_count += (
            data["coverage_ok"]
            .shift(-step, fill_value=False)
            .astype("int8")
        )

    data["forward_coverage_ok"] = (
        future_coverage_count == HORIZON
    )

    # Convert five-session realized variance into volatility.
    data["trailing_5d_rv_pct"] = (
        np.sqrt(data["trailing_5d_variance"]) * 100
    )

    data["forward_5d_rv_pct"] = (
        np.sqrt(data["forward_5d_variance"]) * 100
    )

    # Convert annualized GVZ into an approximate
    # five-trading-day volatility scale.
    data["gvz_5d_equivalent_pct"] = (
        data["GVZCLS"] * np.sqrt(HORIZON / 252)
    )

    eligible = data[
        data["trailing_coverage_ok"]
        & data["forward_coverage_ok"]
    ].copy()

    output_columns = [
        "observation_date",
        "GVZCLS",
        "gvz_5d_equivalent_pct",
        "trailing_5d_rv_pct",
        "forward_5d_rv_pct",
        "valid_1m_returns",
    ]

    result = eligible[output_columns].dropna().reset_index(
        drop=True
    )

    OUTPUT_PATH.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    result.to_parquet(OUTPUT_PATH, index=False)

    print("FIVE-DAY FORECAST DATASET CREATED")
    print("Original aligned dates:", len(data))
    print("Low-coverage dates:", (~data["coverage_ok"]).sum())
    print("Eligible forecast observations:", len(result))
    print(
        "Date range:",
        result["observation_date"].min(),
        "to",
        result["observation_date"].max(),
    )
    print("\nDESCRIPTIVE STATISTICS")
    print(
        result[
            [
                "GVZCLS",
                "gvz_5d_equivalent_pct",
                "trailing_5d_rv_pct",
                "forward_5d_rv_pct",
            ]
        ].describe().round(4).to_string()
    )
    print("\nMissing values:")
    print(result.isna().sum().to_string())
    print("\nSaved:", OUTPUT_PATH)


if __name__ == "__main__":
    main()
