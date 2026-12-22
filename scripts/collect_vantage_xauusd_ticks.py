import csv
import time
from collections import deque
from datetime import datetime, timezone
from pathlib import Path
from globaltrade.data.mt5_recovery import load_last_saved_tick_msc

import MetaTrader5 as mt5


PROJECT_ROOT = Path(__file__).resolve().parents[1]
MT5_PATH = r"C:\Program Files\Vantage Markets MT5 Terminal\terminal64.exe"
SYMBOL = "XAUUSD"

BATCH_SIZE = 10000
POLL_INTERVAL_SECONDS = 0.5
RECONNECT_DELAY_SECONDS = 5
RECENT_KEY_LIMIT = 50000

OUTPUT_DIR = PROJECT_ROOT / "data" / "raw" / "vantage"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

filename = datetime.now(timezone.utc).strftime(
    "xauusd_ticks_%Y%m%d_%H%M%S_UTC.csv"
)
output_path = OUTPUT_DIR / filename

FIELDNAMES = [
    "broker_time_seconds",
    "broker_time_msc",
    "received_at_utc",
    "symbol",
    "bid",
    "ask",
    "spread",
    "last",
    "volume",
    "volume_real",
    "flags",
]


def connect_mt5():
    while True:
        initialized = mt5.initialize(
            path=MT5_PATH,
            timeout=120000,
            portable=False,
        )

        if initialized:
            if mt5.symbol_select(SYMBOL, True):
                print("Connected to Vantage MT5.")
                print("Symbol:", SYMBOL)
                return

            print("Symbol selection failed:", mt5.last_error())
            mt5.shutdown()

        else:
            print("MT5 connection failed:", mt5.last_error())

        print(f"Retrying in {RECONNECT_DELAY_SECONDS} seconds...")
        time.sleep(RECONNECT_DELAY_SECONDS)


def make_tick_key(tick):
    return (
        int(tick["time_msc"]),
        float(tick["bid"]),
        float(tick["ask"]),
        float(tick["last"]),
        int(tick["volume"]),
        float(tick["volume_real"]),
        int(tick["flags"]),
    )


def main():
    collected = 0
    invalid = 0
    duplicates = 0
    cursor_msc = None

    recent_keys = set()
    recent_order = deque()

    start_time = time.monotonic()
    last_report = start_time

    connect_mt5()

    latest_tick = mt5.symbol_info_tick(SYMBOL)

    if latest_tick is None:
        mt5.shutdown()
        raise RuntimeError(
            f"No initial quote available: {mt5.last_error()}"
        )

    if latest_tick.time_msc <= 0:
        mt5.shutdown()
        raise RuntimeError("Initial broker timestamp is invalid.")

    # Recover from the latest timestamp saved in previous CSV files.
    last_saved_msc = load_last_saved_tick_msc(OUTPUT_DIR)

    if last_saved_msc is not None:
        cursor_msc = max(0, last_saved_msc - 1000)

        print("Restart recovery enabled.")
        print("Last saved broker timestamp:", last_saved_msc)
    else:
        cursor_msc = max(0, latest_tick.time_msc - 1000)

        print("No previous tick history found.")
        print("Starting from the latest available quote.")

    print("Tick collection started.")
    print("Output:", output_path)
    print("Batch size:", BATCH_SIZE)
    print("Polling interval:", POLL_INTERVAL_SECONDS, "seconds")
    print("Press Ctrl+C to stop safely.")

    try:
        with output_path.open(
            "w",
            newline="",
            encoding="utf-8",
        ) as file:

            writer = csv.DictWriter(
                file,
                fieldnames=FIELDNAMES,
            )
            writer.writeheader()
            file.flush()

            while True:
                terminal = mt5.terminal_info()

                if terminal is None or not terminal.connected:
                    print("MT5 connection lost. Reconnecting...")
                    mt5.shutdown()
                    connect_mt5()
                    continue

                request_time = datetime.fromtimestamp(
                    cursor_msc / 1000,
                    tz=timezone.utc,
                )

                ticks = mt5.copy_ticks_from(
                    SYMBOL,
                    request_time,
                    BATCH_SIZE,
                    mt5.COPY_TICKS_ALL,
                )

                if ticks is None:
                    print("Tick retrieval failed:", mt5.last_error())
                    print("Reconnecting...")
                    mt5.shutdown()
                    time.sleep(RECONNECT_DELAY_SECONDS)
                    connect_mt5()
                    continue

                if len(ticks) == 0:
                    now = time.monotonic()

                    if now - last_report >= 60:
                        elapsed = int(now - start_time)

                        print(
                            f"Collector alive | "
                            f"Collected: {collected} | "
                            f"Duplicates: {duplicates} | "
                            f"Invalid: {invalid} | "
                            f"Elapsed: {elapsed}s | "
                            f"No new ticks"
                        )

                        last_report = now

                    time.sleep(POLL_INTERVAL_SECONDS)
                    continue

                received_at = datetime.now(timezone.utc).isoformat()

                for tick in ticks:
                    valid = (
                        tick["time_msc"] > 0
                        and tick["bid"] > 0
                        and tick["ask"] > 0
                        and tick["ask"] >= tick["bid"]
                    )

                    if not valid:
                        invalid += 1
                        continue

                    key = make_tick_key(tick)

                    if key in recent_keys:
                        duplicates += 1
                        continue

                    writer.writerow({
                        "broker_time_seconds": int(tick["time"]),
                        "broker_time_msc": int(tick["time_msc"]),
                        "received_at_utc": received_at,
                        "symbol": SYMBOL,
                        "bid": float(tick["bid"]),
                        "ask": float(tick["ask"]),
                        "spread": round(
                            float(tick["ask"]) - float(tick["bid"]),
                            5,
                        ),
                        "last": float(tick["last"]),
                        "volume": int(tick["volume"]),
                        "volume_real": float(tick["volume_real"]),
                        "flags": int(tick["flags"]),
                    })

                    recent_keys.add(key)
                    recent_order.append(key)

                    if len(recent_order) > RECENT_KEY_LIMIT:
                        old_key = recent_order.popleft()
                        recent_keys.discard(old_key)

                    collected += 1

                # Persist each retrieved batch.
                file.flush()

                last_tick_msc = int(ticks[-1]["time_msc"])

                if last_tick_msc >= cursor_msc:
                    cursor_msc = last_tick_msc

                # A full batch may indicate more historical ticks remain.
                if len(ticks) == BATCH_SIZE:
                    print(
                        "Full batch retrieved. "
                        "Continuing from broker timestamp:",
                        cursor_msc,
                    )
                    continue

                now = time.monotonic()

                if now - last_report >= 60:
                    elapsed = int(now - start_time)

                    print(
                        f"Collected: {collected} | "
                        f"Duplicates: {duplicates} | "
                        f"Invalid: {invalid} | "
                        f"Elapsed: {elapsed}s"
                    )

                    last_report = now

                time.sleep(POLL_INTERVAL_SECONDS)

    except KeyboardInterrupt:
        print("\nCollection stopped by user.")

    finally:
        mt5.shutdown()

        print("\nMT5 connection closed.")
        print("Quotes collected:", collected)
        print("Duplicates skipped:", duplicates)
        print("Invalid observations:", invalid)
        print("Output file:", output_path)


if __name__ == "__main__":
    main()
