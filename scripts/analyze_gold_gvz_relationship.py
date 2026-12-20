
from pathlib import Path

import pandas as pd
from scipy.stats import pearsonr, spearmanr


INPUT_PATH = Path(
    "data/processed/xauusd_gvz_5day_forecast.parquet"
)


def analyze_relationship(data, sample_name):
    print(f"\n{sample_name}")
    print("Observations:", len(data))

    comparisons = [
        ("GVZ", "GVZCLS"),
        ("Historical 5-day RV", "trailing_5d_rv_pct"),
    ]

    for label, predictor in comparisons:
        pearson = pearsonr(
            data[predictor],
            data["forward_5d_rv_pct"],
        )

        spearman = spearmanr(
            data[predictor],
            data["forward_5d_rv_pct"],
        )

        print(f"\n{label} versus future 5-day RV")
        print(f"Pearson correlation: {pearson.statistic:.4f}")
        print(f"Pearson p-value: {pearson.pvalue:.6f}")
        print(f"Spearman correlation: {spearman.statistic:.4f}")
        print(f"Spearman p-value: {spearman.pvalue:.6f}")


def main():
    data = pd.read_parquet(INPUT_PATH)

    data["observation_date"] = pd.to_datetime(
        data["observation_date"]
    )

    data = data.sort_values(
        "observation_date"
    ).reset_index(drop=True)

    required_columns = [
        "GVZCLS",
        "trailing_5d_rv_pct",
        "forward_5d_rv_pct",
    ]

    data = data.dropna(
        subset=required_columns
    )

    print("GOLD OPTIONS-IMPLIED VOLATILITY RESEARCH")
    print("Full observations:", len(data))
    print(
        "Date range:",
        data["observation_date"].min(),
        "to",
        data["observation_date"].max(),
    )

    analyze_relationship(
        data,
        "FULL DAILY SAMPLE — OVERLAPPING FORECASTS",
    )

    # Select one forecast origin every five observations.
    # This prevents adjacent five-session targets from overlapping.
    non_overlapping = data.iloc[::5].copy()

    analyze_relationship(
        non_overlapping,
        "NON-OVERLAPPING FIVE-SESSION SAMPLE",
    )


if __name__ == "__main__":
    main()
