
"""
Build the historical XAU/USD M15 feature and trade-label dataset.
Pipeline:
1. Load historical BID and ASK M1 data.
2. Align both price feeds.
3. Build complete M15 candles.
4. Calculate market features.
5. Generate spread-aware long and short trade labels.
6. Validate the labels.
7. Save the resulting dataset as Parquet.
"""

from pathlib import Path

import pandas as pd

from globaltrade.data.market_data import (
    load_dukascopy_parquet,
    align_bid_ask,
    validate_market_data,
    resample_to_m15,
    add_price_features,
    add_atr_feature,
)

from globaltrade.data.labels import create_trade_labels


PROJECT_ROOT = Path(__file__).resolve().parents[1]

OUTPUT_DIR = PROJECT_ROOT / "data" / "processed"

LABELS_OUTPUT_FILE = OUTPUT_DIR / "xauusd_m15_labels_4r.parquet"

DATASET_OUTPUT_FILE = OUTPUT_DIR / "xauusd_m15_dataset_4r.parquet"


def validate_labels(labels: pd.DataFrame) -> None:
    """Validate generated trade labels before saving."""

    if labels.empty:
        raise ValueError("No trade labels were generated.")

    if labels["signal_time"].duplicated().any():
        raise ValueError("Duplicate signal timestamps detected.")

    for column in ["long_profitable", "short_profitable"]:
        if not labels[column].isin([0, 1]).all():
            raise ValueError(f"Invalid binary values in {column}.")

    required_numeric = [
        "long_entry",
        "long_stop",
        "long_target",
        "long_exit",
        "long_pnl",
        "short_entry",
        "short_stop",
        "short_target",
        "short_exit",
        "short_pnl",
    ]

    if labels[required_numeric].isna().any().any():
        raise ValueError("Missing numeric values in trade labels.")

    if not (
        labels.loc[labels["long_exit_reason"] == "TP", "long_pnl"] > 0
    ).all():
        raise ValueError("Invalid long take-profit outcomes.")

    if not (
        labels.loc[labels["long_exit_reason"] == "SL", "long_pnl"] < 0
    ).all():
        raise ValueError("Invalid long stop-loss outcomes.")

    if not (
        labels.loc[labels["short_exit_reason"] == "TP", "short_pnl"] > 0
    ).all():
        raise ValueError("Invalid short take-profit outcomes.")

    if not (
        labels.loc[labels["short_exit_reason"] == "SL", "short_pnl"] < 0
    ).all():
        raise ValueError("Invalid short stop-loss outcomes.")


def main() -> None:
    """Execute the historical labeling pipeline."""

    print("STEP 1: Loading historical BID and ASK data...")

    bid, ask = load_dukascopy_parquet()

    print("BID rows:", len(bid))
    print("ASK rows:", len(ask))

    print("\nSTEP 2: Aligning BID and ASK data...")

    market_data = align_bid_ask(bid, ask)

    validate_market_data(market_data)

    print("Aligned M1 rows:", len(market_data))

    print("\nSTEP 3: Building M15 candles...")

    m15_data = resample_to_m15(market_data)

    print("Complete M15 candles:", len(m15_data))

    print("\nSTEP 4: Calculating market features...")

    features = add_price_features(m15_data)

    features = add_atr_feature(features)

    print("Feature rows:", len(features))

    print("\nSTEP 5: Generating trade labels...")

    labels = create_trade_labels(
        features,
        stop_loss_atr=1.0,
        take_profit_atr=4.0,
        max_holding_candles=8,
    )

    print("Generated labels:", len(labels))

    print("\nSTEP 6: Validating labels...")

    validate_labels(labels)

    print("Label validation passed.")

    print("\nSTEP 7: Joining features and labels...")

    feature_data = features.rename(
        columns={"time": "signal_time"}
    )

    dataset = feature_data.merge(
        labels,
        on="signal_time",
        how="inner",
        validate="one_to_one",
    )

    if len(dataset) != len(labels):
        raise ValueError(
            "Feature-label join changed the number of observations."
        )

    if dataset["signal_time"].duplicated().any():
        raise ValueError("Duplicate signal timestamps in dataset.")

    print("Combined dataset rows:", len(dataset))
    print("Combined dataset columns:", len(dataset.columns))

    print("\nSTEP 8: Saving Parquet datasets...")

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    labels.to_parquet(LABELS_OUTPUT_FILE, index=False)

    dataset.to_parquet(DATASET_OUTPUT_FILE, index=False)

    print("Labels saved to:", LABELS_OUTPUT_FILE)
    print("Training dataset saved to:", DATASET_OUTPUT_FILE)

    print("Saved observations:", len(dataset))

    print("\nDataset columns:")
    print(dataset.columns.tolist())

    print("\nPIPELINE COMPLETED SUCCESSFULLY.")


if __name__ == "__main__":
    main()
