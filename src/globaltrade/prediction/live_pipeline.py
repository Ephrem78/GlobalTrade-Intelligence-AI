
"""
Live XAU/USD prediction pipeline.

Loads recent MT5 candles through the Windows bridge,
calculates model features, and runs the trained TCN model.
"""

import json
import os
from pathlib import Path
from urllib.request import Request, urlopen
from urllib.error import URLError, HTTPError

import pandas as pd

from globaltrade.data.market_data import (
    add_price_features,
    add_atr_feature,
)
from globaltrade.models.features import (
    add_tcn_features,
    FEATURE_COLUMNS,
)
from globaltrade.models.tcn import TCNInference


PROJECT_ROOT = Path(__file__).resolve().parents[3]
MODEL_PATH = PROJECT_ROOT / "artifacts" / "models" / "xauusd_short_tcn_4r.pt"

MT5_BRIDGE_URL = os.environ.get(
    "GLOBALTRADE_MT5_BRIDGE_URL",
    "http://172.28.48.1:8001",
)
MT5_BRIDGE_TOKEN = os.environ.get(
    "GLOBALTRADE_MT5_BRIDGE_TOKEN"
)

M15_INTERVAL = pd.Timedelta(minutes=15)
FRESHNESS_THRESHOLD_SECONDS = 1800


def load_recent_m15(count=1000):
    """
    Retrieve completed M15 candles from the Windows MT5 bridge.
    """

    if not MT5_BRIDGE_TOKEN:
        raise RuntimeError(
            "MT5 bridge authentication token is not configured."
        )

    request = Request(
        url=f"{MT5_BRIDGE_URL}/candles/m15?count={count}",
        headers={
            "Authorization": f"Bearer {MT5_BRIDGE_TOKEN}",
        },
        method="GET",
    )

    try:
        with urlopen(request, timeout=30) as response:
            payload = json.loads(response.read().decode("utf-8"))

    except HTTPError as exc:
        raise RuntimeError(
            f"MT5 bridge returned HTTP {exc.code}."
        ) from exc

    except (URLError, TimeoutError) as exc:
        raise RuntimeError(
            "Could not connect to the MT5 data bridge."
        ) from exc

    if payload.get("instrument") != "XAU/USD":
        raise RuntimeError("Unexpected instrument returned by MT5 bridge.")

    if payload.get("timeframe") != "M15":
        raise RuntimeError("Unexpected timeframe returned by MT5 bridge.")

    data = pd.DataFrame(payload["candles"])

    if data.empty:
        raise RuntimeError("MT5 bridge returned no candles.")

    data["time"] = pd.to_datetime(data["time"], utc=True)

    return data.sort_values("time").reset_index(drop=True)


def calculate_data_freshness(last_candle_time, now=None):
    """
    Measure how long ago the latest completed candle closed.
    """

    last_candle_time = pd.Timestamp(last_candle_time)

    if last_candle_time.tzinfo is None:
        raise ValueError("Candle timestamp must include a timezone.")

    last_candle_time = last_candle_time.tz_convert("UTC")

    if now is None:
        now = pd.Timestamp.now(tz="UTC")
    else:
        now = pd.Timestamp(now)

    if now.tzinfo is None:
        raise ValueError("Current time must include a timezone.")

    now = now.tz_convert("UTC")

    candle_close_time = last_candle_time + M15_INTERVAL

    data_age_seconds = (
        now - candle_close_time
    ).total_seconds()

    if data_age_seconds < 0:
        freshness = "future_timestamp"
    elif data_age_seconds > FRESHNESS_THRESHOLD_SECONDS:
        freshness = "stale"
    else:
        freshness = "fresh"

    return {
        "candle_close_time": str(candle_close_time),
        "data_age_seconds": round(data_age_seconds, 2),
        "data_freshness": freshness,
    }


def generate_live_prediction(model=None):
    """
    Generate a SHORT probability from recent MT5 market data.
    """

    # Load recent completed M15 candles through the bridge.
    data = load_recent_m15(count=1000)

    # Calculate upstream market features.
    data = add_price_features(data)
    data = add_atr_feature(data)

    # Calculate the nine trained TCN features.
    data = add_tcn_features(data)

   
    # Identify the beginning of the latest trading session.
    latest_session_start = data.index[
        data["new_session"]
    ].max()

    # Keep only candles from the latest trading session.
    current_session = data.loc[latest_session_start:].copy()

    # Keep rows with all nine model features.
    valid_data = current_session.dropna(
        subset=FEATURE_COLUMNS
    ).copy()

    valid_data["signal_time"] = valid_data["time"]

    # Require 32 valid consecutive M15 observations.
    
    if len(valid_data) < 32:
        return {
            "status": "warming_up",
            "instrument": "XAU/USD",
            "model": "TCN",
            "prediction_target": "SHORT profitable outcome",
            "data_source": "Vantage MT5",
            "required_observations": 32,
            "available_observations": len(valid_data),
            "latest_candle_time": str(data["time"].iloc[-1]),
            "message": "Waiting for 32 valid consecutive M15 candles.",
        }


    # Measure freshness using the latest available candle.
    freshness = calculate_data_freshness(
        valid_data["time"].iloc[-1]
    )

    # Load the model only when one was not provided.
    if model is None:
        model = TCNInference.load(MODEL_PATH)

    # Generate the SHORT probability.
    probability = model.predict_probability(valid_data)

    # Return a structured prediction.
    return {
        "instrument": "XAU/USD",
        "model": "TCN",
        "prediction_target": "SHORT profitable outcome",
        "short_probability": probability,
        "short_probability_percent": round(
            probability * 100, 2
        ),
        "signal_time": str(
            valid_data["time"].iloc[-1]
        ),
        "data_source": "Vantage MT5",
        "observations": len(valid_data),
        **freshness,
    }
