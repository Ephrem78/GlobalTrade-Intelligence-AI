
import unittest

from globaltrade.prediction.live_pipeline import (
    calculate_data_freshness,
)


class TestLivePipelineFreshness(unittest.TestCase):

    def test_fresh_candle(self):
        result = calculate_data_freshness(
            last_candle_time="2026-12-22 10:00:00+00:00",
            now="2026-12-22 10:20:00+00:00",
        )

        self.assertEqual(
            result["candle_close_time"],
            "2026-12-22 10:15:00+00:00",
        )
        self.assertEqual(result["data_age_seconds"], 300)
        self.assertEqual(result["data_freshness"], "fresh")

    def test_stale_candle(self):
        result = calculate_data_freshness(
            last_candle_time="2026-12-22 10:00:00+00:00",
            now="2026-12-22 10:50:00+00:00",
        )

        self.assertEqual(result["data_age_seconds"], 2100)
        self.assertEqual(result["data_freshness"], "stale")

    def test_future_candle_timestamp(self):
        result = calculate_data_freshness(
            last_candle_time="2026-12-22 10:15:00+00:00",
            now="2026-12-22 10:20:00+00:00",
        )

        self.assertEqual(result["data_age_seconds"], -600)
        self.assertEqual(
            result["data_freshness"],
            "future_timestamp",
        )

    def test_naive_candle_timestamp_is_rejected(self):
        with self.assertRaises(ValueError):
            calculate_data_freshness(
                last_candle_time="2026-12-22 10:00:00",
                now="2026-12-22 10:20:00+00:00",
            )

    def test_naive_current_time_is_rejected(self):
        with self.assertRaises(ValueError):
            calculate_data_freshness(
                last_candle_time="2026-12-22 10:00:00+00:00",
                now="2026-12-22 10:20:00",
            )
