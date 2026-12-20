
import numpy as np
import pandas as pd

from scripts.train_xauusd_baseline import load_dataset


MAX_INDICATION_AGE = 8
MIN_IMPULSE_BODY_ATR = 0.75
CLOSE_LOCATION_THRESHOLD = 0.70
MIN_CORRECTION_DEPTH = 0.20
MAX_CORRECTION_DEPTH = 0.80

ICC_FEATURES = [
    "bullish_indication",
    "bearish_indication",
    "bullish_indication_age",
    "bearish_indication_age",
    "bullish_impulse_body_atr",
    "bearish_impulse_body_atr",
    "bullish_correction_depth",
    "bearish_correction_depth",
    "bullish_correction_valid",
    "bearish_correction_valid",
    "bullish_continuation",
    "bearish_continuation",
]


def add_icc_features(data):
    data = data.copy()
    data = data.sort_values("signal_time").reset_index(drop=True)

    open_price = data["open_bid"].to_numpy(dtype=float)
    high = data["high_bid"].to_numpy(dtype=float)
    low = data["low_bid"].to_numpy(dtype=float)
    close = data["close_bid"].to_numpy(dtype=float)
    atr = data["atr_14"].to_numpy(dtype=float)

    times = pd.to_datetime(data["signal_time"], utc=True)

    # A missing 15-minute candle starts a new independent sequence.
    new_segment = (
        times.diff() > pd.Timedelta(minutes=15)
    ).fillna(True)

    segment_ids = new_segment.cumsum().to_numpy()

    candle_range = high - low
    body = np.abs(close - open_price)

    body_atr = np.divide(
        body,
        atr,
        out=np.zeros(len(data), dtype=float),
        where=atr > 0,
    )

    close_location = np.divide(
        close - low,
        candle_range,
        out=np.full(len(data), 0.5, dtype=float),
        where=candle_range > 0,
    )

    bullish_impulse = (
        (close > open_price)
        & (body_atr >= MIN_IMPULSE_BODY_ATR)
        & (close_location >= CLOSE_LOCATION_THRESHOLD)
        & (candle_range > 0)
    )

    bearish_impulse = (
        (close < open_price)
        & (body_atr >= MIN_IMPULSE_BODY_ATR)
        & (close_location <= 1 - CLOSE_LOCATION_THRESHOLD)
        & (candle_range > 0)
    )

    features = {
        name: np.zeros(len(data), dtype=float)
        for name in ICC_FEATURES
    }

    segment_starts = np.flatnonzero(
        np.r_[True, segment_ids[1:] != segment_ids[:-1]]
    )
    segment_ends = np.r_[segment_starts[1:], len(data)]

    for segment_start, segment_end in zip(
        segment_starts, segment_ends
    ):
        for i in range(segment_start, segment_end):

            search_start = max(
                segment_start,
                i - MAX_INDICATION_AGE,
            )

            # Only candles before the current candle can be indications.
            for direction, impulse_array in (
                ("bullish", bullish_impulse),
                ("bearish", bearish_impulse),
            ):
                candidates = np.flatnonzero(
                    impulse_array[search_start:i]
                )

                if len(candidates) == 0:
                    continue

                # Use the most recent indication in this direction.
                impulse_index = search_start + candidates[-1]

                age = i - impulse_index

                impulse_high = high[impulse_index]
                impulse_low = low[impulse_index]
                impulse_range = impulse_high - impulse_low

                if impulse_range <= 0:
                    continue

                features[f"{direction}_indication"][i] = 1.0
                features[f"{direction}_indication_age"][i] = age
                features[
                    f"{direction}_impulse_body_atr"
                ][i] = body_atr[impulse_index]

                # At least one candle must occur after the indication
                # before a correction can be evaluated.
                if i <= impulse_index + 1:
                    continue

                correction_highs = high[impulse_index + 1:i]
                correction_lows = low[impulse_index + 1:i]

                if direction == "bullish":
                    correction_extreme = np.min(correction_lows)

                    depth = (
                        impulse_high - correction_extreme
                    ) / impulse_range

                    invalidated = correction_extreme <= impulse_low

                    swing_level = np.max(correction_highs)

                    continuation = (
                        not invalidated
                        and MIN_CORRECTION_DEPTH <= depth
                        <= MAX_CORRECTION_DEPTH
                        and close[i] > swing_level
                    )

                else:
                    correction_extreme = np.max(correction_highs)

                    depth = (
                        correction_extreme - impulse_low
                    ) / impulse_range

                    invalidated = correction_extreme >= impulse_high

                    swing_level = np.min(correction_lows)

                    continuation = (
                        not invalidated
                        and MIN_CORRECTION_DEPTH <= depth
                        <= MAX_CORRECTION_DEPTH
                        and close[i] < swing_level
                    )

                features[
                    f"{direction}_correction_depth"
                ][i] = depth

                correction_valid = (
                    not invalidated
                    and MIN_CORRECTION_DEPTH <= depth
                    <= MAX_CORRECTION_DEPTH
                )

                features[
                    f"{direction}_correction_valid"
                ][i] = float(correction_valid)

                features[
                    f"{direction}_continuation"
                ][i] = float(continuation)

    for name, values in features.items():
        data[name] = values

    return data


def main():
    print("Loading XAU/USD dataset...")
    data = load_dataset()

    print("Building causal ICC features...")
    data = add_icc_features(data)

    print("\nICC FEATURE FREQUENCIES")
    print("-" * 45)

    for name in ICC_FEATURES:
        count = int(data[name].sum())

        print(
            f"{name}: {count:,} "
            f"({count / len(data):.2%})"
        )

    print("\nCORRECTION DEPTH SUMMARY")

    for direction in ("bullish", "bearish"):
        column = f"{direction}_correction_depth"

        valid_values = data.loc[
            data[f"{direction}_correction_valid"] == 1,
            column,
        ]

        print(f"\n{direction.capitalize()}:")

        if valid_values.empty:
            print("No valid corrections found.")
        else:
            print(valid_values.describe().round(4))

    print("\nDATA QUALITY")
    print("-" * 45)
    print("Observations:", len(data))
    print("Missing ICC values:", int(
        data[ICC_FEATURES].isna().sum().sum()
    ))

    print("\nICC FEATURE RESEARCH COMPLETED.")


if __name__ == "__main__":
    main()
