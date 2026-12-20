
from pathlib import Path

import numpy as np
import pandas as pd

from globaltrade.data.market_data import (
    load_dukascopy_parquet,
    align_bid_ask,
)


OUTPUT_PATH = Path(
    "data/processed/xauusd_daily_realized_volatility.parquet"
)


def main():
    bid, ask = load_dukascopy_parquet()

    data = align_bid_ask(bid, ask)
    data = data.sort_values("time").reset_index(drop=True)

    # Calculate the midpoint price.
    data["mid_close"] = (
        data["close_bid"] + data["close_ask"]
    ) / 2

    # Convert timestamps to the New York calendar.
    new_york_time = data["time"].dt.tz_convert(
        "America/New_York"
    )

    data["observation_date"] = new_york_time.dt.date

    # Calculate one-minute log returns.
    data["log_return"] = np.log(
        data["mid_close"]
    ).diff()

    # Keep only returns between consecutive minutes.
    consecutive_minute = (
        data["time"].diff() == pd.Timedelta(minutes=1)
    )

    data.loc[
        ~consecutive_minute,
        "log_return",
    ] = np.nan

    valid = data.dropna(subset=["log_return"]).copy()

    # Aggregate squared returns by New York calendar date.
    daily = (
        valid.groupby("observation_date")
        .agg(
            realized_variance=(
                "log_return",
                lambda x: np.sum(np.square(x)),
            ),
            valid_1m_returns=("log_return", "count"),
            first_timestamp_utc=("time", "min"),
            last_timestamp_utc=("time", "max"),
            gold_close=("mid_close", "last"),
        )
        .reset_index()
    )

    # Express realized volatility as a percentage.
    daily["realized_volatility_pct"] = (
        np.sqrt(daily["realized_variance"]) * 100
    )

    OUTPUT_PATH.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    daily.to_parquet(OUTPUT_PATH, index=False)

    print("DAILY GOLD VOLATILITY DATASET CREATED")
    print("Rows:", len(daily))
    print("Date range:",
          daily["observation_date"].min(),
          "to",
          daily["observation_date"].max())
    print("Columns:", daily.columns.tolist())
    print("Missing values:", daily.isna().sum().sum())
    print("Minimum 1-minute returns:",
          daily["valid_1m_returns"].min())
    print("Median 1-minute returns:",
          daily["valid_1m_returns"].median())
    print("Maximum 1-minute returns:",
          daily["valid_1m_returns"].max())
    print("Saved:", OUTPUT_PATH)


if __name__ == "__main__":
    main()
