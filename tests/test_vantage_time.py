import unittest
from datetime import datetime, timezone

from globaltrade.data.vantage_time import vantage_server_to_utc


class TestVantageTime(unittest.TestCase):

    def test_winter_conversion(self):
        result = vantage_server_to_utc(
            datetime(2026, 12, 22, 2, 15)
        )

        self.assertEqual(
            result,
            datetime(2026, 12, 22, 0, 15, tzinfo=timezone.utc),
        )

    def test_summer_conversion(self):
        result = vantage_server_to_utc(
            datetime(2026, 7, 15, 3, 15)
        )

        self.assertEqual(
            result,
            datetime(2026, 7, 15, 0, 15, tzinfo=timezone.utc),
        )

    def test_spring_transition_is_rejected(self):
        with self.assertRaises(ValueError):
            vantage_server_to_utc(
                datetime(2026, 3, 8, 9, 30)
            )

    def test_autumn_transition_is_rejected(self):
        with self.assertRaises(ValueError):
            vantage_server_to_utc(
                datetime(2026, 11, 1, 8, 30)
            )

    def test_timezone_aware_input_is_rejected(self):
        with self.assertRaises(ValueError):
            vantage_server_to_utc(
                datetime(
                    2026, 12, 22, 2, 15,
                    tzinfo=timezone.utc,
                )
            )

    def test_non_datetime_input_is_rejected(self):
        with self.assertRaises(TypeError):
            vantage_server_to_utc("2026-12-22 02:15:00")


if __name__ == "__main__":
    unittest.main()
