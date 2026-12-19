"""
Feature engineering for the GlobalTrade XAU/USD TCN.

The formulas reproduce the original research feature pipeline.
Upstream inputs such as log_return, momentum_4, and atr_14
must already have been calculated.
"""

import numpy as np
import pandas as pd


FEATURE_COLUMNS = [
    "candle_body_atr",
    "candle_range_atr",
    "upper_wick_atr",
    "lower_wick_atr",
    "log_return",
    "momentum_4",
    "atr_percentage",
    "spread_atr",
    "atr_regime",
]

REQUIRED_INPUT_COLUMNS = [
    "open_bid",
    "high_bid",
    "low_bid",
    "close_bid",
    "close_ask",
    "log_return",
    "momentum_4",
    "atr_14",
]


def add_tcn_features(data):
    """
    Add the nine features expected by the trained TCN.

    This function does not calculate ATR, returns, or momentum.
    Those are upstream market-data responsibilities.
    """

    if not isinstance(data, pd.DataFrame):
        raise TypeError("Input must be a pandas DataFrame.")

    missing_columns = [
        column
        for column in REQUIRED_INPUT_COLUMNS
        if column not in data.columns
    ]

    if missing_columns:
        raise ValueError(
            f"Missing required input columns: {missing_columns}"
        )

    if data.empty:
        raise ValueError("Input market data is empty.")

    data = data.copy()

    atr = data["atr_14"]

    if (atr.dropna() <= 0).any():
        raise ValueError("ATR must be positive.")

    if (data["close_bid"].dropna() <= 0).any():
        raise ValueError("Closing bid prices must be positive.")

    data["candle_body_atr"] = (
        data["close_bid"] - data["open_bid"]
    ) / atr

    data["candle_range_atr"] = (
        data["high_bid"] - data["low_bid"]
    ) / atr

    data["upper_wick_atr"] = (
        data["high_bid"]
        - data[["open_bid", "close_bid"]].max(axis=1)
    ) / atr

    data["lower_wick_atr"] = (
        data[["open_bid", "close_bid"]].min(axis=1)
        - data["low_bid"]
    ) / atr

    data["atr_percentage"] = (
        atr / data["close_bid"]
    )

    # Match the original research calculation:
    # use previous ATR values, not the current ATR.
    historical_atr = atr.shift(1)

    data["atr_regime"] = historical_atr.rolling(
        window=32,
        min_periods=32,
    ).rank(pct=True)

    data["spread_atr"] = (
        data["close_ask"] - data["close_bid"]
    ) / atr

    return data
