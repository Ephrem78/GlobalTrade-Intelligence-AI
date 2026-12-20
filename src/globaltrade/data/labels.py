
import pandas as pd


def create_trade_labels(
    data: pd.DataFrame,
    stop_loss_atr: float = 1.0,
    take_profit_atr: float = 1.5,
    max_holding_candles: int = 4,
) -> pd.DataFrame:
    """
    Simulate spread-aware long and short trades.

    Each signal uses ATR from the completed signal candle.
    Entry occurs at the next candle's opening quote.
    Future candles are used only to calculate training labels.
    """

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
        "atr_14",
        "new_session",
    ]

    missing_columns = set(required_columns) - set(data.columns)

    if missing_columns:
        raise ValueError(f"Missing columns: {missing_columns}")

    if data.empty:
        raise ValueError("Market dataset is empty.")

    if stop_loss_atr <= 0 or take_profit_atr <= 0:
        raise ValueError("ATR multipliers must be positive.")

    if max_holding_candles < 1:
        raise ValueError("Holding period must be at least one candle.")

    if data["time"].isnull().any():
        raise ValueError("Missing timestamps detected.")

    if data["time"].duplicated().any():
        raise ValueError("Duplicate timestamps detected.")

    if not data["time"].is_monotonic_increasing:
        raise ValueError("Timestamps are not chronological.")

    segment_id = data["new_session"].astype(bool).cumsum()

    results = []

    for _, segment in data.groupby(segment_id, sort=False):
        segment = segment.reset_index(drop=True)

        for signal_index in range(
            len(segment) - max_holding_candles
        ):
            signal = segment.iloc[signal_index]

            atr = signal["atr_14"]

            if pd.isna(atr) or atr <= 0:
                continue

            future = segment.iloc[
                signal_index + 1:
                signal_index + 1 + max_holding_candles
            ]

            if len(future) != max_holding_candles:
                continue

            entry_candle = future.iloc[0]

            long_entry = entry_candle["open_ask"]
            short_entry = entry_candle["open_bid"]

            long_stop = long_entry - stop_loss_atr * atr
            long_target = long_entry + take_profit_atr * atr

            short_stop = short_entry + stop_loss_atr * atr
            short_target = short_entry - take_profit_atr * atr

            long_exit = None
            short_exit = None
            long_reason = None
            short_reason = None
            long_exit_bar = None
            short_exit_bar = None


            for _, candle in future.iterrows():

                # LONG: only evaluate while the trade is still open.

                if long_exit is None:

                    if candle["open_bid"] <= long_stop:
                        long_exit = candle["open_bid"]
                        long_reason = "SL"

                    elif candle["open_bid"] >= long_target:
                        long_exit = candle["open_bid"]
                        long_reason = "TP"

                    elif (
                        candle["low_bid"] <= long_stop
                        and candle["high_bid"] >= long_target
                    ):
                        long_exit = long_stop
                        long_reason = "SL"

                    elif candle["low_bid"] <= long_stop:
                        long_exit = long_stop
                        long_reason = "SL"

                    elif candle["high_bid"] >= long_target:
                        long_exit = long_target
                        long_reason = "TP"

                    if long_exit is not None:
                        long_exit_bar = candle["time"]

                # SHORT: only evaluate while the trade is still open.

                if short_exit is None:

                    if candle["open_ask"] >= short_stop:
                        short_exit = candle["open_ask"]
                        short_reason = "SL"

                    elif candle["open_ask"] <= short_target:
                        short_exit = candle["open_ask"]
                        short_reason = "TP"

                    elif (
                        candle["high_ask"] >= short_stop
                        and candle["low_ask"] <= short_target
                    ):
                        short_exit = short_stop
                        short_reason = "SL"

                    elif candle["high_ask"] >= short_stop:
                        short_exit = short_stop
                        short_reason = "SL"

                    elif candle["low_ask"] <= short_target:
                        short_exit = short_target
                        short_reason = "TP"

                    if short_exit is not None:
                        short_exit_bar = candle["time"]

                if long_exit is not None and short_exit is not None:
                    break


            # Close unresolved trades at the fourth candle's close.

            last_candle = future.iloc[-1]

            if long_exit is None:
                long_exit = last_candle["close_bid"]
                long_reason = "TIME"
                long_exit_bar = last_candle["time"]

            if short_exit is None:
                short_exit = last_candle["close_ask"]
                short_reason = "TIME"
                short_exit_bar = last_candle["time"]

            long_pnl = long_exit - long_entry
            short_pnl = short_entry - short_exit

            results.append({
                "signal_time": signal["time"],
                "entry_time": entry_candle["time"],
                "long_entry": long_entry,
                "long_stop": long_stop,
                "long_target": long_target,
                "long_exit": long_exit,
                "long_exit_reason": long_reason,
                "long_exit_candle_start": long_exit_bar,
                "long_pnl": long_pnl,
                "long_profitable": int(long_pnl > 0),
                "short_entry": short_entry,
                "short_stop": short_stop,
                "short_target": short_target,
                "short_exit": short_exit,
                "short_exit_reason": short_reason,
                "short_exit_candle_start": short_exit_bar,
                "short_pnl": short_pnl,
                "short_profitable": int(short_pnl > 0),
            })

    return pd.DataFrame(results)
