import unittest

from globaltrade.data.quality import validate_tick_data


class TestTickDataQuality(unittest.TestCase):

    def setUp(self):
        # Create valid sample tick records.
        self.rows = [
            {
                "symbol": "XAUUSD",
                "broker_time_msc": 1000,
                "bid": 3700.00,
                "ask": 3700.22,
                "spread": 0.22,
            },
            {
                "symbol": "XAUUSD",
                "broker_time_msc": 1100,
                "bid": 3700.10,
                "ask": 3700.32,
                "spread": 0.22,
            },
            {
                "symbol": "XAUUSD",
                "broker_time_msc": 1250,
                "bid": 3700.20,
                "ask": 3700.42,
                "spread": 0.22,
            },
        ]

    def test_valid_tick_data(self):
        # Validate a dataset containing correct tick records.
        report = validate_tick_data(self.rows)

        self.assertEqual(report["total_records"], 3)
        self.assertEqual(report["invalid_prices"], 0)
        self.assertEqual(report["invalid_spreads"], 0)
        self.assertEqual(report["duplicate_timestamps"], 0)
        self.assertEqual(report["out_of_order_records"], 0)

    def test_invalid_prices_are_detected(self):
        # Create a tick where ask is lower than bid.
        rows = [dict(row) for row in self.rows]
        rows[0]["ask"] = 3699.00

        report = validate_tick_data(rows)

        self.assertEqual(report["invalid_prices"], 1)

    def test_invalid_spreads_are_detected(self):
        # Create a tick whose recorded spread is incorrect.
        rows = [dict(row) for row in self.rows]
        rows[0]["spread"] = 0.50

        report = validate_tick_data(rows)

        self.assertEqual(report["invalid_spreads"], 1)

    def test_duplicate_timestamps_are_detected(self):
        # Give two records the same timestamp.
        rows = [dict(row) for row in self.rows]
        rows[1]["broker_time_msc"] = 1000

        report = validate_tick_data(rows)

        self.assertEqual(report["duplicate_timestamps"], 1)

    def test_out_of_order_records_are_detected(self):
        # Move the third record before the second record in time.
        rows = [dict(row) for row in self.rows]
        rows[2]["broker_time_msc"] = 1050

        report = validate_tick_data(rows)

        self.assertEqual(report["out_of_order_records"], 1)

    def test_empty_dataset_raises_error(self):
        # An empty dataset cannot be validated.
        with self.assertRaises(ValueError):
            validate_tick_data([])

    def test_interval_statistics(self):
        # Check the time difference between consecutive ticks.
        report = validate_tick_data(self.rows)

        self.assertEqual(report["minimum_interval_ms"], 100)
        self.assertEqual(report["maximum_interval_ms"], 150)
        self.assertEqual(report["average_interval_ms"], 125.0)

    def test_malformed_numeric_values_are_handled(self):
        # Create a record with an invalid bid value.
        rows = [dict(row) for row in self.rows]
        rows[1]["bid"] = "invalid"

        # The validator should report the malformed record.
        report = validate_tick_data(rows)

        self.assertEqual(report["malformed_records"], 1)


if __name__ == "__main__":
    unittest.main()
