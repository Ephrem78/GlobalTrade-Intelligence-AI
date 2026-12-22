
"""
Live XAU/USD prediction pipeline.

Loads recent MT5 candles, calculates model features,
and runs the trained TCN model.
"""

from pathlib import Path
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

M15_INTERVAL = pd.Timedelta(minutes=15)
FRESHNESS_THRESHOLD_SECONDS = 1800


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
    from globaltrade.data.mt5_history import load_recent_m15
    # Load recent completed M15 candles.
    data = load_recent_m15(count=300)

    # Calculate upstream market features.
    data = add_price_features(data)
    data = add_atr_feature(data)

    # Calculate the nine trained TCN features.
    data = add_tcn_features(data)

    # Keep rows with complete model features.
    valid_data = data.dropna(
        subset=FEATURE_COLUMNS
    ).copy()

    valid_data["signal_time"] = valid_data["time"]

    # Require at least 32 valid observations.
    if len(valid_data) < 32:
        raise ValueError(
            "Not enough valid observations for TCN inference."
        )

    # Measure freshness using the latest available candle.
    freshness = calculate_data_freshness(
        data["time"].iloc[-1]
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
