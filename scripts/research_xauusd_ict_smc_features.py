import pandas as pd

from scripts.train_xauusd_baseline import load_dataset


def add_ict_smc_features(data):
    data = data.copy()

    previous_high = (
        data["high_bid"]
        .rolling(window=20, min_periods=20)
        .max()
        .shift(1)
    )

    previous_low = (
        data["low_bid"]
        .rolling(window=20, min_periods=20)
        .min()
        .shift(1)
    )

    atr = data["atr_14"]

    # Liquidity sweeps: cross a previous range boundary,
    # then close back inside that boundary.
    data["sweep_previous_high"] = (
        (data["high_bid"] > previous_high)
        & (data["close_bid"] < previous_high)
    ).astype("int8")

    data["sweep_previous_low"] = (
        (data["low_bid"] < previous_low)
        & (data["close_bid"] > previous_low)
    ).astype("int8")

    # Range breaks: candle closes beyond a previous boundary.
    data["break_previous_high"] = (
        data["close_bid"] > previous_high
    ).astype("int8")

    data["break_previous_low"] = (
        data["close_bid"] < previous_low
    ).astype("int8")

    # Three-candle fair value gaps, normalized by ATR.
    data["bearish_fvg_atr"] = (
        (data["low_bid"].shift(2) - data["high_bid"])
        / atr
    ).clip(lower=0)

    data["bullish_fvg_atr"] = (
        (data["low_bid"] - data["high_bid"].shift(2))
        / atr
    ).clip(lower=0)

    # Directional candle displacement, normalized by ATR.
    data["bearish_displacement_atr"] = (
        (data["open_bid"] - data["close_bid"])
        / atr
    ).clip(lower=0)

    data["bullish_displacement_atr"] = (
        (data["close_bid"] - data["open_bid"])
        / atr
    ).clip(lower=0)

    return data


def main():
    print("Loading original XAU/USD dataset...")
    data = load_dataset()

    print("Creating ICT/SMC research features...")
    data = add_ict_smc_features(data)

    features = [
        "sweep_previous_high",
        "sweep_previous_low",
        "break_previous_high",
        "break_previous_low",
        "bearish_fvg_atr",
        "bullish_fvg_atr",
        "bearish_displacement_atr",
        "bullish_displacement_atr",
    ]

    valid = data.dropna(subset=features).copy()

    print("\nDATA QUALITY")
    print("-" * 40)
    print("Original observations:", len(data))
    print("Valid feature observations:", len(valid))
    print("First valid timestamp:", valid["signal_time"].min())
    print("Last valid timestamp:", valid["signal_time"].max())

    print("\nEVENT FREQUENCY")
    print("-" * 40)

    binary_features = [
        "sweep_previous_high",
        "sweep_previous_low",
        "break_previous_high",
        "break_previous_low",
    ]

    for feature in binary_features:
        count = int(valid[feature].sum())
        percentage = count / len(valid) * 100

        print(
            f"{feature}: {count} events "
            f"({percentage:.2f}%)"
        )

    print("\nCONTINUOUS FEATURE DISTRIBUTIONS")
    print("-" * 40)

    continuous_features = [
        "bearish_fvg_atr",
        "bullish_fvg_atr",
        "bearish_displacement_atr",
        "bullish_displacement_atr",
    ]

    print(
        valid[continuous_features]
        .describe(percentiles=[0.50, 0.90, 0.95, 0.99])
        .round(4)
    )

    print("\nICT/SMC FEATURE RESEARCH COMPLETED.")
    print("Original dataset and model were not modified.")


if __name__ == "__main__":
    main()
