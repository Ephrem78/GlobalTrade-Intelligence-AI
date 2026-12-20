import math
import json
from datetime import datetime, timezone
from pathlib import Path

DATA_DIR = Path("data/raw/fred")

CPI_RELEASE_TIMES = {
    "2024-02-13": datetime(2024, 2, 13, 13, 30, tzinfo=timezone.utc),
    "2025-02-12": datetime(2025, 2, 12, 13, 30, tzinfo=timezone.utc),
    "2026-02-13": datetime(2026, 2, 13, 13, 30, tzinfo=timezone.utc),
}

def load_cpi_vintage_records():
    files = sorted(
        DATA_DIR.glob(
            "CPIAUCSL_vintage_changes_*_vintage_changes_*.json"
        )
    )

    if not files:
        raise FileNotFoundError(
            f"No normalized CPI vintage files found in {DATA_DIR}"
        )

    records = []

    for file_path in files:
        with file_path.open("r", encoding="utf-8") as file:
            batch = json.load(file)

        if not isinstance(batch, list):
            raise ValueError(
                f"Expected a list of records in {file_path}"
            )

        records.extend(batch)

    validate_no_duplicate_cpi_records(records)

    return records


def validate_no_duplicate_cpi_records(records):
    seen = set()

    for record in records:
        key = (
            record["observation_date"],
            record["vintage_date"],
        )

        if key in seen:
            raise ValueError(
                f"Duplicate CPI observation-vintage pair: {key}"
            )

        seen.add(key)



def validate_cpi_record(record):
    required_fields = {
        "observation_date",
        "vintage_date",
        "value",
    }

    if not isinstance(record, dict):
        raise ValueError("CPI record must be a dictionary.")

    missing_fields = required_fields - record.keys()

    if missing_fields:
        raise ValueError(
            f"CPI record is missing fields: {missing_fields}"
        )

    try:
        observation_date = datetime.strptime(
            record["observation_date"],
            "%Y-%m-%d",
        ).date()

        vintage_date = datetime.strptime(
            record["vintage_date"],
            "%Y-%m-%d",
        ).date()

    except (TypeError, ValueError):
        raise ValueError("CPI dates must use YYYY-MM-DD format.")

    if vintage_date < observation_date:
        raise ValueError("CPI vintage cannot precede its observation date.")

    value = record["value"]

    if value is None:
        return False

    if isinstance(value, bool):
        raise ValueError("CPI value cannot be a boolean.")

    try:
        numeric_value = float(value)
    except (TypeError, ValueError):
        raise ValueError("CPI value must be numeric or None.")

    if not math.isfinite(numeric_value):
        raise ValueError("CPI value must be finite.")

    return True


def select_latest_cpi_vintage(
    observation_date,
    decision_timestamp,
    records,
):
    if decision_timestamp.tzinfo is None:
        raise ValueError("Decision timestamp must include a timezone.")

    decision_timestamp = decision_timestamp.astimezone(timezone.utc)

    eligible_records = []

    for record in records:
        has_valid_value = validate_cpi_record(record)

        if record["observation_date"] != observation_date:
            continue

        vintage_date = record["vintage_date"]

        if vintage_date not in CPI_RELEASE_TIMES:
            raise ValueError(
                f"Unverified CPI release timestamp: {vintage_date}"
            )

        if not has_valid_value:
            continue

        release_timestamp = CPI_RELEASE_TIMES[vintage_date]

        if release_timestamp <= decision_timestamp:
            eligible_records.append(record)

    if not eligible_records:
        return None

    return max(
        eligible_records,
        key=lambda record: CPI_RELEASE_TIMES[record["vintage_date"]],
    )
