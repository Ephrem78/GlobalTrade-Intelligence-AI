
"""
Convert raw MT5 ticks into one-minute bid and ask candles.
"""

import pandas as pd


REQUIRED_COLUMNS = [
    "broker_time_msc",
    "bid",
    "ask",
]


def ticks_to_m1(ticks: pd.DataFrame) -> pd.DataFrame:
    """
    Convert tick observations into M1 OHLC candles.
    """

    # Check that the input is a DataFrame.
    if not isinstance(ticks, pd.DataFrame):
        raise TypeError("Input must be a pandas DataFrame.")

    # Check that all required columns exist.
    missing = [
        column for column in REQUIRED_COLUMNS
        if column not in ticks.columns
    ]

    if missing:
        raise ValueError(f"Missing columns: {missing}")

    # Reject an empty input.
    if ticks.empty:
        raise ValueError("Tick data is empty.")

    # Keep only the columns needed for candle construction.
    data = ticks[REQUIRED_COLUMNS].copy()

    # Convert broker timestamps from milliseconds to UTC.
    data["time"] = pd.to_datetime(
        data["broker_time_msc"],
        unit="ms",
        utc=True,
        errors="coerce",
    )

    # Convert prices to numeric values.
    data["bid"] = pd.to_numeric(data["bid"], errors="coerce")
    data["ask"] = pd.to_numeric(data["ask"], errors="coerce")

    # Remove invalid timestamps and prices.
    data = data.dropna(subset=["time", "bid", "ask"])

    # Keep only valid bid and ask prices.
    data = data[
        (data["bid"] > 0)
        & (data["ask"] >= data["bid"])
    ]

    if data.empty:
        raise ValueError("No valid tick observations remain.")

    # Sort ticks chronologically.
    data = data.sort_values("time")

    # Use timestamps as the DataFrame index.
    data = data.set_index("time")

    # Aggregate bid prices into one-minute OHLC candles.
    bid = data["bid"].resample("1min").ohlc()

    # Aggregate ask prices into one-minute OHLC candles.
    ask = data["ask"].resample("1min").ohlc()

    # Give each column its expected market-data name.
    bid.columns = [
        "open_bid",
        "high_bid",
        "low_bid",
        "close_bid",
    ]

    ask.columns = [
        "open_ask",
        "high_ask",
        "low_ask",
        "close_ask",
    ]

    # Combine bid and ask candles.
    candles = bid.join(ask, how="inner")

    # Remove minutes without valid observations.
    candles = candles.dropna()

    # Return the completed M1 candle data.
    return candles
