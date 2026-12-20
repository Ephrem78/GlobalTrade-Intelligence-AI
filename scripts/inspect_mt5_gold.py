
from datetime import datetime, timezone

import MetaTrader5 as mt5

MT5_PATH = r"C:\Program Files\Vantage Markets MT5 Terminal\terminal64.exe"

if not mt5.initialize(path=MT5_PATH, timeout=60000):
    raise RuntimeError(f"MT5 initialization failed: {mt5.last_error()}")

try:
    symbols = []

    for pattern in ("*XAU*", "*GOLD*"):
        matches = mt5.symbols_get(group=pattern)

        if matches:
            symbols.extend(matches)

    # Remove duplicate symbols.
    unique_symbols = {
        symbol.name: symbol
        for symbol in symbols
    }

    if not unique_symbols:
        print("No Gold symbols found.")
        raise SystemExit(1)

    for name, info in unique_symbols.items():
        print(f"\nSymbol: {name}")
        print("Visible:", info.visible)
        print("Digits:", info.digits)
        print("Point:", info.point)
        print("Contract size:", info.trade_contract_size)
        print("Minimum volume:", info.volume_min)

        if not info.visible:
            mt5.symbol_select(name, True)

        tick = mt5.symbol_info_tick(name)

        if tick is None:
            print("No tick available:", mt5.last_error())
            continue

        timestamp = datetime.fromtimestamp(
            tick.time_msc / 1000,
            tz=timezone.utc,
        )

        print("UTC timestamp:", timestamp.isoformat())
        print("Bid:", tick.bid)
        print("Ask:", tick.ask)
        print("Spread:", round(tick.ask - tick.bid, 5))

finally:
    mt5.shutdown()
