
import unittest

from globaltrade.decision.signal_review_engine import SignalReviewEngine


class TestSignalReviewEngine(unittest.TestCase):

    def setUp(self):
        self.engine = SignalReviewEngine()

        self.research = {
            "status": "success",
        }

        self.prediction = {
            "status": "success",
            "short_probability": 0.65,
            "prediction_target": "SHORT profitable outcome",
        }

        self.grounding = {
            "passed": True,
        }

        self.readiness = {
            "status": "ready",
            "ready": True,
        }

    def test_accepts_valid_signal(self):
        result = self.engine.evaluate(
            self.research,
            self.prediction,
            self.grounding,
            self.readiness,
        )

        self.assertEqual(result["decision"], "ACCEPT")
        self.assertTrue(
            result["eligible_for_paper_trading_evaluation"]
        )

    def test_rejects_unready_model(self):
        readiness = {
            "status": "not_ready",
            "ready": False,
        }

        result = self.engine.evaluate(
            self.research,
            self.prediction,
            self.grounding,
            readiness,
        )

        self.assertEqual(result["decision"], "REJECT")

    def test_missing_research_returns_insufficient_evidence(self):
        research = {"status": "failed"}

        result = self.engine.evaluate(
            research,
            self.prediction,
            self.grounding,
            self.readiness,
        )

        self.assertEqual(
            result["decision"],
            "INSUFFICIENT_EVIDENCE",
        )

    def test_failed_grounding_returns_insufficient_evidence(self):
        grounding = {"passed": False}

        result = self.engine.evaluate(
            self.research,
            self.prediction,
            grounding,
            self.readiness,
        )

        self.assertEqual(
            result["decision"],
            "INSUFFICIENT_EVIDENCE",
        )

    def test_missing_probability_returns_insufficient_evidence(self):
        prediction = self.prediction.copy()
        del prediction["short_probability"]

        result = self.engine.evaluate(
            self.research,
            prediction,
            self.grounding,
            self.readiness,
        )

        self.assertEqual(
            result["decision"],
            "INSUFFICIENT_EVIDENCE",
        )

    def test_probability_outside_valid_range(self):
        prediction = self.prediction.copy()
        prediction["short_probability"] = 1.5

        result = self.engine.evaluate(
            self.research,
            prediction,
            self.grounding,
            self.readiness,
        )

        self.assertEqual(
            result["decision"],
            "INSUFFICIENT_EVIDENCE",
        )

    def test_wrong_prediction_target(self):
        prediction = self.prediction.copy()
        prediction["prediction_target"] = "LONG profitable outcome"

        result = self.engine.evaluate(
            self.research,
            prediction,
            self.grounding,
            self.readiness,
        )

        self.assertEqual(
            result["decision"],
            "INSUFFICIENT_EVIDENCE",
        )

    def test_invalid_input_type(self):
        with self.assertRaises(TypeError):
            self.engine.evaluate(
                None,
                self.prediction,
                self.grounding,
                self.readiness,
            )


if __name__ == "__main__":
    unittest.main()
