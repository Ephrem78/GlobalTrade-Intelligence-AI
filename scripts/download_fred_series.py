import os
import json
from pathlib import Path
from datetime import datetime, timezone

import requests
from dotenv import load_dotenv

# Load environment variables from the project root .env file.
PROJECT_ROOT = Path(__file__).resolve().parent.parent

ENV_FILE = PROJECT_ROOT / ".env"

load_dotenv(dotenv_path=ENV_FILE)

# Retrieve the FRED API key without exposing it.
FRED_API_KEY = os.getenv("FRED_API_KEY")

if not FRED_API_KEY:
    raise RuntimeError(
        "FRED_API_KEY is missing. Check the project's .env file."
    )

FRED_API_URL = "https://api.stlouisfed.org/fred/series/observations"

FRED_VINTAGE_DATES_URL = (
    "https://api.stlouisfed.org/fred/series/vintagedates"
)


def fetch_fred_observations(
    series_id: str,
    observation_start: str,
) -> dict:
    """Download observations for one FRED series."""

    params = {
        "series_id": series_id,
        "api_key": FRED_API_KEY,
        "file_type": "json",
        "observation_start": observation_start,
        "limit": 100000,
        "sort_order": "asc",
    }

    response = requests.get(
        FRED_API_URL,
        params=params,
        timeout=30,
    )

    response.raise_for_status()

    return response.json()

def fetch_fred_vintage_dates(
    series_id: str,
    start_date: str,
    end_date: str,
) -> list:
    """Retrieve historical vintage dates for one FRED series."""

    params = {
        "series_id": series_id,
        "api_key": FRED_API_KEY,
        "file_type": "json",
        "realtime_start": start_date,
        "realtime_end": end_date,
        "limit": 10000,
        "sort_order": "asc",
    }

    response = requests.get(
        FRED_VINTAGE_DATES_URL,
        params=params,
        timeout=30,
    )

    response.raise_for_status()

    data = response.json()

    vintage_dates = data.get("vintage_dates")

    if not isinstance(vintage_dates, list):
        raise ValueError(
            f"Invalid vintage dates response for {series_id}."
        )

    if len(vintage_dates) != data.get("count"):
        raise ValueError(
            f"Incomplete vintage dates response for {series_id}."
        )

    return vintage_dates

def fetch_fred_vintage_observations(
    series_id: str,
    vintage_date: str,
    observation_start: str,
    observation_end: str,
) -> dict:
    """Retrieve observations as recorded in a specific historical vintage."""

    params = {
        "series_id": series_id,
        "api_key": FRED_API_KEY,
        "file_type": "json",
        "observation_start": observation_start,
        "observation_end": observation_end,
        "vintage_dates": vintage_date,
        "output_type": 2,
        "limit": 100000,
        "sort_order": "asc",
    }

    response = requests.get(
        FRED_API_URL,
        params=params,
        timeout=30,
    )

    response.raise_for_status()

    return response.json()

def fetch_fred_vintage_changes(
    series_id: str,
    observation_start: str,
    observation_end: str,
    vintage_start: str,
    vintage_end: str,
) -> dict:
    """Retrieve new and revised observations across a vintage period."""

    params = {
        "series_id": series_id,
        "api_key": FRED_API_KEY,
        "file_type": "json",
        "observation_start": observation_start,
        "observation_end": observation_end,
        "realtime_start": vintage_start,
        "realtime_end": vintage_end,
        "output_type": 3,
        "limit": 100000,
        "sort_order": "asc",
    }

    response = requests.get(
        FRED_API_URL,
        params=params,
        timeout=30,
    )

    response.raise_for_status()

    return response.json()

def parse_fred_vintage_changes(
    data: dict,
    series_id: str,
) -> list[dict]:
    """Convert FRED vintage changes into normalized records."""

    observations = data.get("observations")

    if not isinstance(observations, list):
        raise ValueError(
            "FRED response does not contain a valid observations list."
        )

    expected_count = data.get("count")

    if expected_count != len(observations):
        raise ValueError(
            "Incomplete vintage changes response."
        )

    prefix = f"{series_id}_"
    records = []

    for observation in observations:

        observation_date = observation.get("date")

        if not observation_date:
            raise ValueError(
                "Observation is missing its date."
            )

        for column, raw_value in observation.items():

            if not column.startswith(prefix):
                continue

            vintage_date_raw = column[len(prefix):]

            if len(vintage_date_raw) != 8 or not vintage_date_raw.isdigit():
                raise ValueError(
                    f"Invalid vintage column: {column}"
                )

            vintage_date = (
                f"{vintage_date_raw[:4]}-"
                f"{vintage_date_raw[4:6]}-"
                f"{vintage_date_raw[6:]}"
            )

            value = (
                None if raw_value == "." else float(raw_value)
            )

            records.append({
                "observation_date": observation_date,
                "vintage_date": vintage_date,
                "value": value,
            })

    return records

def parse_fred_vintage_observations(
    data: dict,
    series_id: str,
    vintage_date: str,
) -> list[dict]:
    """Convert FRED vintage observations into normalized records."""

    observations = data.get("observations")

    if not isinstance(observations, list):
        raise ValueError(
            "FRED response does not contain a valid observations list."
        )

    expected_count = data.get("count")

    if expected_count != len(observations):
        raise ValueError(
            "Incomplete vintage observations response."
        )

    vintage_column = (
        f"{series_id}_{vintage_date.replace('-', '')}"
    )

    records = []

    for observation in observations:

        if "date" not in observation:
            raise ValueError(
                "Observation is missing its date."
            )

        if vintage_column not in observation:
            raise ValueError(
                f"Missing vintage column: {vintage_column}"
            )

        raw_value = observation[vintage_column]

        if raw_value == ".":
            value = None
        else:
            value = float(raw_value)

        records.append({
            "observation_date": observation["date"],
            "vintage_date": vintage_date,
            "value": value,
        })

    return records

def fetch_fred_series_metadata(series_id: str) -> dict:
    """Retrieve descriptive metadata for a FRED series."""
  
    response = requests.get(
        "https://api.stlouisfed.org/fred/series",
        params={
            "series_id": series_id,
            "api_key": FRED_API_KEY,
            "file_type": "json",
        },
        timeout=30,
    )

    response.raise_for_status()

    data = response.json()
    series_list = data.get("seriess", [])

    if len(series_list) != 1:
        raise ValueError(
            f"Expected one metadata record for {series_id}, "
            f"received {len(series_list)}."
        )

    return series_list[0]

def validate_response(data: dict) -> None:
    """Check that the FRED response contains all expected observations."""

    observations = data.get("observations")

    if not isinstance(observations, list):
        raise ValueError("FRED response does not contain a valid observations list.")

    expected_count = data.get("count")
    actual_count = len(observations)

    if expected_count is None:
        raise ValueError("FRED response is missing its observation count.")

    if actual_count != expected_count:
        raise ValueError(
            f"Incomplete FRED response: expected {expected_count} "
            f"observations, received {actual_count}."
        )

    print("RESPONSE VALIDATION")
    print("Expected observations:", expected_count)
    print("Received observations:", actual_count)
    print("Completeness: 100%")

def save_raw_response(data: dict, series_id: str) -> Path:
    """Save the original FRED response as a JSON file."""

    raw_data_dir = PROJECT_ROOT / "data" / "raw" / "fred"
    raw_data_dir.mkdir(parents=True, exist_ok=True)

    retrieval_time = datetime.now(timezone.utc)
    timestamp = retrieval_time.strftime("%Y%m%dT%H%M%SZ")

    file_path = raw_data_dir / f"{series_id}_{timestamp}.json"

    with file_path.open("w", encoding="utf-8") as file:
        json.dump(data, file, indent=4)

    print("\nRAW DATA SAVED")
    print("File:", file_path)
    print("Retrieval time (UTC):", retrieval_time.isoformat())

    return file_path

def save_normalized_vintage_changes(
    records: list[dict],
    series_id: str,
) -> Path:
    """Save normalized historical vintage changes as JSON."""

    output_dir = PROJECT_ROOT / "data" / "raw" / "fred"
    output_dir.mkdir(parents=True, exist_ok=True)

    timestamp = datetime.now(timezone.utc).strftime(
        "%Y%m%dT%H%M%SZ"
    )

    file_path = output_dir / (
        f"{series_id}_vintage_changes_{timestamp}.json"
    )

    with file_path.open("w", encoding="utf-8") as file:
        json.dump(records, file, indent=4)

    print("\nNORMALIZED DATA SAVED")
    print("File:", file_path)
    print("Records:", len(records))

    return file_path

def main() -> None:
    series_ids = [
        "DFII10",
        "DGS10",
        "DTWEXBGS",
        "CPIAUCSL",
        "UNRATE",
        "PAYEMS",
    ]

    observation_start = "2020-01-01"

    for series_id in series_ids:
        print(f"\n{'=' * 50}")
        print(f"PROCESSING: {series_id}")
        print("=" * 50)

        metadata = fetch_fred_series_metadata(series_id)

        print("Title:", metadata["title"])
        print("Units:", metadata["units"])
        print("Frequency:", metadata["frequency"])

        data = fetch_fred_observations(
            series_id=series_id,
            observation_start=observation_start,
        )

        validate_response(data)

        file_path = save_raw_response(data, series_id)

        print("Saved:", file_path)

    print("\n" + "=" * 60)
    print("COLLECTING HISTORICAL VINTAGE CHANGES")
    print("=" * 60)

    vintage_start = "2020-01-01"
    vintage_end = datetime.now(timezone.utc).date().isoformat()

    start_year = int(vintage_start[:4])
    end_year = int(vintage_end[:4])

    for series_id in series_ids:

        print(f"\nPROCESSING VINTAGES: {series_id}")

        for year in range(start_year, end_year + 1):

            batch_start = max(
                vintage_start,
                f"{year}-01-01",
            )

            batch_end = min(
                vintage_end,
                f"{year}-12-31",
            )

            print(
                f"\nVINTAGE PERIOD: {batch_start} to {batch_end}"
            )

            data = fetch_fred_vintage_changes(
                series_id=series_id,
                observation_start=observation_start,
                observation_end=vintage_end,
                vintage_start=batch_start,
                vintage_end=batch_end,
            )

            validate_response(data)

            batch_name = (
                f"{series_id}_vintage_changes_{year}"
            )

            raw_path = save_raw_response(
                data,
                batch_name,
            )

            records = parse_fred_vintage_changes(
                data=data,
                series_id=series_id,
            )

            normalized_path = save_normalized_vintage_changes(
                records=records,
                series_id=batch_name,
            )

            print("Raw response:", raw_path)
            print("Normalized response:", normalized_path)


if __name__ == "__main__":
    main()

