"""
Load completed M15 candles from MetaTrader 5.
"""

import os

import pandas as pd
import MetaTrader5 as mt5

from globaltrade.data.vantage_time import vantage_server_to_utc


MT5_TERMINAL_PATH = os.getenv(
    "MT5_TERMINAL_PATH",
    r"C:\Program Files\Vantage Markets MT5 Terminal\terminal64.exe",
)

MT5_TIMEOUT_MS = 60000


def load_recent_m15(symbol="XAUUSD", count=300):
    """
    Load recent completed M15 candles from MT5.
    """

    if count < 1:
        raise ValueError("Count must be positive.")

    if not mt5.initialize(
        path=MT5_TERMINAL_PATH,
        timeout=MT5_TIMEOUT_MS,
    ):
        raise RuntimeError(
            f"MT5 initialization failed: {mt5.last_error()}"
        )

    try:
        rates = mt5.copy_rates_from_pos(
            symbol,
            mt5.TIMEFRAME_M15,
            1,
            count,
        )

        if rates is None or len(rates) == 0:
            raise RuntimeError(
                f"No M15 candles returned: {mt5.last_error()}"
            )

        data = pd.DataFrame(rates)

        server_times = pd.to_datetime(
            data["time"],
            unit="s",
        )

        data["time"] = server_times.map(
            vantage_server_to_utc
        )

        data = data.rename(
            columns={
                "open": "open_bid",
                "high": "high_bid",
                "low": "low_bid",
                "close": "close_bid",
            }
        )

        spread = data["spread"] * 0.01

        data["open_ask"] = data["open_bid"] + spread
        data["high_ask"] = data["high_bid"] + spread
        data["low_ask"] = data["low_bid"] + spread
        data["close_ask"] = data["close_bid"] + spread

        return data.sort_values("time").reset_index(drop=True)

    finally:
        mt5.shutdown()
