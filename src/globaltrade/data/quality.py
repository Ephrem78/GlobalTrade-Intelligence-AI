import math


def validate_tick_data(rows):
    """
    Inspect MT5 tick records and return a data-quality report.

    Malformed records are counted and excluded from calculations.
    The supplied records are never modified.
    """

    if not rows:
        raise ValueError("Tick dataset is empty.")

    required_fields = [
        "symbol",
        "bid",
        "ask",
        "spread",
    ]

    timestamp_field = (
        "broker_time_msc"
        if "broker_time_msc" in rows[0]
        else "tick_time_msc"
    )

    if timestamp_field not in rows[0]:
        raise ValueError("Missing broker timestamp field.")

    required_fields.append(timestamp_field)

    missing_fields = [
        field
        for field in required_fields
        if field not in rows[0]
    ]

    if missing_fields:
        raise ValueError(
            f"Missing required fields: {missing_fields}"
        )

    timestamps = []
    invalid_prices = 0
    invalid_spreads = 0
    malformed_records = 0

    for row in rows:
        try:
            timestamp = int(row[timestamp_field])
            bid = float(row["bid"])
            ask = float(row["ask"])
            spread = float(row["spread"])

            if not all(
                math.isfinite(value)
                for value in (bid, ask, spread)
            ):
                raise ValueError("Non-finite numeric value.")

        except (KeyError, TypeError, ValueError, OverflowError):
            malformed_records += 1
            continue

        timestamps.append(timestamp)

        if (
            timestamp <= 0
            or bid <= 0
            or ask <= 0
            or ask < bid
        ):
            invalid_prices += 1

        calculated_spread = ask - bid

        if (
            spread < 0
            or abs(calculated_spread - spread) > 0.00001
        ):
            invalid_spreads += 1

    duplicate_timestamps = (
        len(timestamps) - len(set(timestamps))
    )

    out_of_order = sum(
        timestamps[index] < timestamps[index - 1]
        for index in range(1, len(timestamps))
    )

    intervals = [
        timestamps[index] - timestamps[index - 1]
        for index in range(1, len(timestamps))
    ]

    return {
        "total_records": len(rows),
        "malformed_records": malformed_records,
        "invalid_prices": invalid_prices,
        "invalid_spreads": invalid_spreads,
        "duplicate_timestamps": duplicate_timestamps,
        "out_of_order_records": out_of_order,
        "minimum_interval_ms": (
            min(intervals) if intervals else None
        ),
        "maximum_interval_ms": (
            max(intervals) if intervals else None
        ),
        "average_interval_ms": (
            round(sum(intervals) / len(intervals), 2)
            if intervals else None
        ),
    }
