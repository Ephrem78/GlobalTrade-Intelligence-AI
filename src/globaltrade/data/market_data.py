from pathlib import Path
import numpy as np
import pandas as pd
import os


PROJECT_ROOT = Path(
    os.environ.get(
        "GLOBALTRADE_PROJECT_ROOT",
        Path(__file__).resolve().parents[3],
    )
)
RAW_DATA_DIR = PROJECT_ROOT / "data" / "raw" / "dukascopy"

PARQUET_DATA_DIR = (
    PROJECT_ROOT
    / "data"
    / "raw"
    / "dukascopy_2y"
    / "m1"
    / "Forex"
    / "Metals"
    / "XAU-USD"
)


def load_market_data():
    bid_path = RAW_DATA_DIR / "XAUUSD_M1_BID.csv"
    ask_path = RAW_DATA_DIR / "XAUUSD_M1_ASK.csv"

    bid = pd.read_csv(bid_path, parse_dates=["time"])
    ask = pd.read_csv(ask_path, parse_dates=["time"])

    return bid, ask


def align_bid_ask(bid, ask):
    merged = bid.merge(
        ask,
        on="time",
        how="inner",
        suffixes=("_bid", "_ask"),
        validate="one_to_one",
    )

    merged["close_spread"] = (
        merged["close_ask"] - merged["close_bid"]
    )

    return merged

def validate_market_data(data):
    required_columns = [
        "time",
        "open_bid",
        "high_bid",
        "low_bid",
        "close_bid",
        "open_ask",
        "high_ask",
        "low_ask",
        "close_ask",
    ]

    missing_columns = set(required_columns) - set(data.columns)

    if missing_columns:
        raise ValueError(f"Missing columns: {missing_columns}")

    if data.empty:
        raise ValueError("Market dataset is empty.")

    if data[required_columns].isnull().any().any():
        raise ValueError("Market data contains missing values.")

    if data["time"].duplicated().any():
        raise ValueError("Duplicate timestamps detected.")

    if not data["time"].is_monotonic_increasing:
        raise ValueError("Timestamps are not chronological.")

    if (data["close_spread"] < 0).any():
        raise ValueError("Negative closing spreads detected.")

    return True

def resample_to_m15(data):
    indexed = data.set_index("time")

    bid = indexed[
        ["open_bid", "high_bid", "low_bid", "close_bid"]
    ].resample("15min").agg({
        "open_bid": "first",
        "high_bid": "max",
        "low_bid": "min",
        "close_bid": "last",
    })

    ask = indexed[
        ["open_ask", "high_ask", "low_ask", "close_ask"]
    ].resample("15min").agg({
        "open_ask": "first",
        "high_ask": "max",
        "low_ask": "min",
        "close_ask": "last",
    })

    counts = indexed["close_bid"].resample("15min").count()

    m15 = bid.join(ask)
    m15 = m15[counts == 15].dropna()

    return m15.reset_index()

def add_price_features(data):
    data = data.copy()

    data["time_diff"] = data["time"].diff()

    data["new_session"] = data["time_diff"] != pd.Timedelta(minutes=15)

    data["log_return"] = np.log(
        data["close_bid"] / data["close_bid"].shift(1)
    )

    data["momentum_4"] = (
        data["close_bid"] / data["close_bid"].shift(4) - 1
    )

    data.loc[data["new_session"], "log_return"] = np.nan

    session_id = data["new_session"].cumsum()

    data["momentum_4"] = data.groupby(session_id)["close_bid"].transform(
        lambda prices: prices / prices.shift(4) - 1
    )

    return data

def add_atr_feature(data):
    data = data.copy()

    session_id = data["new_session"].cumsum()

    previous_close = data.groupby(session_id)["close_bid"].shift(1)

    high_low = data["high_bid"] - data["low_bid"]

    high_previous_close = (
        data["high_bid"] - previous_close
    ).abs()

    low_previous_close = (
        data["low_bid"] - previous_close
    ).abs()

    data["true_range"] = pd.concat(
        [
            high_low,
            high_previous_close,
            low_previous_close,
        ],
        axis=1,
    ).max(axis=1)

    data["atr_14"] = data.groupby(session_id)["true_range"].transform(
        lambda values: values.rolling(window=14).mean()
    )

    return data

def load_dukascopy_parquet():
    """Load historical XAU/USD M1 BID and ASK data from Parquet files."""

    bid_dir = PARQUET_DATA_DIR / "BID"
    ask_dir = PARQUET_DATA_DIR / "ASK"

    bid_files = sorted(bid_dir.glob("*.parquet"))
    ask_files = sorted(ask_dir.glob("*.parquet"))

    if not bid_files:
        raise FileNotFoundError(
            f"No BID Parquet files found in {bid_dir}"
        )

    if not ask_files:
        raise FileNotFoundError(
            f"No ASK Parquet files found in {ask_dir}"
        )

    bid = pd.concat(
        [pd.read_parquet(path) for path in bid_files],
        ignore_index=True,
    )

    ask = pd.concat(
        [pd.read_parquet(path) for path in ask_files],
        ignore_index=True,
    )

    return bid, ask
