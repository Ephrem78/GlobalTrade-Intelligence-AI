
from datetime import datetime, timezone

from globaltrade.data.cpi import (
    load_cpi_vintage_records,
    select_latest_cpi_vintage,
)


OBSERVATION_DATE = "2024-01-01"


def main():
    records = load_cpi_vintage_records()

    print("TOTAL NORMALIZED CPI RECORDS:", len(records))

    test_cases = [
        (
            "Before initial release",
            datetime(2024, 2, 13, 13, 29, 59, tzinfo=timezone.utc),
        ),
        (
            "After initial release",
            datetime(2024, 2, 13, 13, 30, 1, tzinfo=timezone.utc),
        ),
        (
            "Before 2025 revision",
            datetime(2025, 2, 12, 13, 29, 59, tzinfo=timezone.utc),
        ),
        (
            "After 2025 revision",
            datetime(2025, 2, 12, 13, 30, 1, tzinfo=timezone.utc),
        ),
        (
            "Before 2026 revision",
            datetime(2026, 2, 13, 13, 29, 59, tzinfo=timezone.utc),
        ),
        (
            "After 2026 revision",
            datetime(2026, 2, 13, 13, 30, 1, tzinfo=timezone.utc),
        ),
    ]

    for description, decision_timestamp in test_cases:
        result = select_latest_cpi_vintage(
            OBSERVATION_DATE,
            decision_timestamp,
            records,
        )

        print("\nTEST:", description)
        print("DECISION TIME:", decision_timestamp.isoformat())

        if result is None:
            print("AVAILABLE CPI: None")
        else:
            print("AVAILABLE CPI:", result["value"])
            print("SELECTED VINTAGE:", result["vintage_date"])


if __name__ == "__main__":
    main()
