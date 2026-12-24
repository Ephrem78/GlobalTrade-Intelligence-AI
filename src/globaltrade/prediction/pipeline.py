"""
Prediction pipeline for GlobalTrade Intelligence AI.

Connects historical market data, feature engineering,
and the trained XAU/USD SHORT TCN model.
"""
import os

import pandas as pd
from functools import lru_cache
from globaltrade.data.market_data import (
    load_dukascopy_parquet,
    align_bid_ask,
    resample_to_m15,
    add_price_features,
    add_atr_feature,
)

from globaltrade.models.features import add_tcn_features
from globaltrade.models.tcn import TCNInference


MLFLOW_TRACKING_URI = os.environ.get(
    "MLFLOW_TRACKING_URI",
    "http://localhost:5000",
)

TCN_MLFLOW_RUN_ID = os.environ.get(
    "GLOBALTRADE_TCN_MLFLOW_RUN_ID",
    "3fa767f279514cd4860b96767632c3bd",
)

@lru_cache(maxsize=1)
def load_tcn_model():
    return TCNInference.load_from_mlflow(
        run_id=TCN_MLFLOW_RUN_ID,
        tracking_uri=MLFLOW_TRACKING_URI,
    )


def generate_prediction(model=None):
    """Generate a SHORT probability from the latest valid data."""

    # 1. Load historical BID and ASK market data.
    bid, ask = load_dukascopy_parquet()

    # 2. Align BID and ASK prices.
    data = align_bid_ask(bid, ask)

    # 3. Convert M1 data into M15 candles.
    data = resample_to_m15(data)

    # 4. Calculate upstream market indicators.
    data = add_price_features(data)
    data = add_atr_feature(data)

    # 5. Generate the nine features expected by the TCN.
    data = add_tcn_features(data)

    # 6. Prepare the timestamp expected by TCN inference.
    data["signal_time"] = data["time"]

    # 7. Keep rows with complete model features.
    feature_columns = [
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

    valid_data = data.dropna(
        subset=feature_columns
    ).copy()

    if len(valid_data) < 32:
        raise ValueError(
            "Not enough valid observations for TCN inference."
        )

    # 8. Load the trained model.
    if model is None:
        model = load_tcn_model()
        
    # 9. Generate the latest SHORT probability.
    probability = model.predict_probability(valid_data)

    # 10. Return the prediction result.
    return {
        "instrument": "XAU/USD",
        "model": "TCN",
        "prediction_target": "SHORT profitable outcome",
        "short_probability": probability,
        "short_probability_percent": round(
            probability * 100, 2
        ),
        "signal_time": str(
            valid_data["signal_time"].iloc[-1]
        ),
        "data_source": "Dukascopy historical data",
    }
