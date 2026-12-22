import csv
from pathlib import Path


def load_last_saved_tick_msc(output_dir: Path):
    """
    Find the newest saved broker timestamp across existing CSV files.

    Supports both older and newer MT5 CSV schemas.
    """
    latest_msc = None

    for csv_path in output_dir.glob("*.csv"):
        try:
            with csv_path.open(
                "r",
                newline="",
                encoding="utf-8",
            ) as file:
                reader = csv.DictReader(file)

                for row in reader:
                    timestamp = (
                        row.get("broker_time_msc")
                        or row.get("tick_time_msc")
                    )

                    if not timestamp:
                        continue

                    try:
                        timestamp = int(timestamp)
                    except (ValueError, TypeError):
                        continue

                    if timestamp > 0 and (
                        latest_msc is None
                        or timestamp > latest_msc
                    ):
                        latest_msc = timestamp

        except (OSError, csv.Error) as error:
            print(f"Could not read {csv_path.name}: {error}")

    return latest_msc
