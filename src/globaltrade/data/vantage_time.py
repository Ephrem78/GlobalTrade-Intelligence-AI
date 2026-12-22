"""
Convert Vantage MT5 server timestamps into UTC.
"""

from datetime import datetime, timedelta, timezone
from zoneinfo import ZoneInfo


NEW_YORK = ZoneInfo("America/New_York")
UTC = timezone.utc

SERVER_TO_NEW_YORK_HOURS = 7


def vantage_server_to_utc(server_time):
    """
    Convert a naive Vantage server timestamp into UTC.

    Reject timestamps that are ambiguous or nonexistent
    because of daylight-saving transitions.
    """

    if not isinstance(server_time, datetime):
        raise TypeError("server_time must be a datetime.")

    if server_time.tzinfo is not None:
        raise ValueError(
            "Expected a naive Vantage server timestamp."
        )

    new_york_time = (
        server_time
        - timedelta(hours=SERVER_TO_NEW_YORK_HOURS)
    )

    first = new_york_time.replace(
        tzinfo=NEW_YORK,
        fold=0,
    )

    second = new_york_time.replace(
        tzinfo=NEW_YORK,
        fold=1,
    )

    first_round_trip = (
        first.astimezone(UTC)
        .astimezone(NEW_YORK)
        .replace(tzinfo=None)
    )

    second_round_trip = (
        second.astimezone(UTC)
        .astimezone(NEW_YORK)
        .replace(tzinfo=None)
    )

    if (
        first_round_trip != new_york_time
        or second_round_trip != new_york_time
    ):
        raise ValueError(
            "Nonexistent Vantage timestamp during DST transition."
        )

    if first.utcoffset() != second.utcoffset():
        raise ValueError(
            "Ambiguous Vantage timestamp during DST transition."
        )

    return first.astimezone(UTC)
