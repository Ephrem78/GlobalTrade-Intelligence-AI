from collections import Counter
from datetime import datetime, timezone

import MetaTrader5 as mt5

MT5_PATH = r"C:\Program Files\Vantage Markets MT5 Terminal\terminal64.exe"
SYMBOL = "XAUUSD"
WINDOW_MS = 30_000
BATCH_SIZE = 10_000


def to_utc(timestamp_msc):
    return datetime.fromtimestamp(
        timestamp_msc / 1000,
        tz=timezone.utc,
    )


def signatures(ticks):
    if ticks is None:
        return None

    return [
        tuple(tick[field].item() for field in ticks.dtype.names)
        for tick in ticks
    ]


def main():
    if not mt5.initialize(
        path=MT5_PATH,
        timeout=120000,
        portable=False,
    ):
        raise RuntimeError(f"MT5 initialization failed: {mt5.last_error()}")

    try:
        if not mt5.symbol_select(SYMBOL, True):
            raise RuntimeError(f"Symbol selection failed: {mt5.last_error()}")

        latest = mt5.symbol_info_tick(SYMBOL)

        if latest is None or latest.time_msc <= 0:
            raise RuntimeError(f"No valid latest tick: {mt5.last_error()}")

        end_msc = int(latest.time_msc)
        start_msc = end_msc - WINDOW_MS

        start = to_utc(start_msc)
        end = to_utc(end_msc)

        print("Symbol:", SYMBOL)
        print("Latest broker timestamp:", end_msc)
        print("Test interval:", start, "to", end)

        range_ticks = mt5.copy_ticks_range(
            SYMBOL,
            start,
            end,
            mt5.COPY_TICKS_ALL,
        )

        from_ticks = mt5.copy_ticks_from(
            SYMBOL,
            start,
            BATCH_SIZE,
            mt5.COPY_TICKS_ALL,
        )

        if range_ticks is None or from_ticks is None:
            raise RuntimeError(f"Tick retrieval failed: {mt5.last_error()}")

        print("\n--- Retrieval comparison ---")
        print("Range tick count:", len(range_ticks))
        print("From tick count:", len(from_ticks))
        print("From batch limit:", BATCH_SIZE)

        range_signatures = signatures(range_ticks)
        from_signatures = signatures(from_ticks)

        if len(range_ticks) <= BATCH_SIZE:
            print(
                "Range equals from:",
                range_signatures == from_signatures[:len(range_ticks)],
            )
        else:
            print("Range exceeds from batch limit; full comparison unavailable.")

        counts = Counter(
            int(tick["time_msc"])
            for tick in range_ticks
        )

        repeated = [
            (timestamp, count)
            for timestamp, count in counts.items()
            if count > 1
        ]

        print("\n--- Timestamp analysis ---")
        print("Unique millisecond timestamps:", len(counts))
        print("Timestamps containing multiple ticks:", len(repeated))
        print(
            "Maximum ticks in one millisecond:",
            max(counts.values(), default=0),
        )

        midpoint = start_msc + (end_msc - start_msc) // 2

        first_window = mt5.copy_ticks_range(
            SYMBOL,
            start,
            to_utc(midpoint),
            mt5.COPY_TICKS_ALL,
        )

        second_window = mt5.copy_ticks_range(
            SYMBOL,
            to_utc(midpoint + 1),
            end,
            mt5.COPY_TICKS_ALL,
        )

        if first_window is None or second_window is None:
            raise RuntimeError(f"Window retrieval failed: {mt5.last_error()}")

        combined = signatures(first_window) + signatures(second_window)

        print("\n--- Adjacent window analysis ---")
        print("First window ticks:", len(first_window))
        print("Second window ticks:", len(second_window))
        print("Combined ticks:", len(combined))
        print("Full range ticks:", len(range_ticks))
        print("Windows preserve exact sequence:", combined == range_signatures)

    finally:
        mt5.shutdown()
        print("\nMT5 connection closed.")


if __name__ == "__main__":
    main()
