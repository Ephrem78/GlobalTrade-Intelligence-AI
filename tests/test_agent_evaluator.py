import unittest

from globaltrade.agents.evaluator import AgentEvaluator


class TestAgentEvaluator(unittest.TestCase):

    def setUp(self):
        self.evaluator = AgentEvaluator()

        self.report = {
            "market": "XAU/USD",
            "research": {
                "status": "success",
                "findings": (
                    "Historical research evidence. "
                    "[source: research.md, chunk: 0]"
                ),
                "evidence": [
                    "[source: research.md, chunk: 0]"
                ],
                "retrieved_chunks": 1,
                "evidence_details": [
                    {
                        "source": "research.md",
                        "chunk_index": 0,
                        "text": "Historical research evidence.",
                    }
                ],
            },
            "prediction": {
                "status": "success",
                "prediction_target": "SHORT profitable outcome",
                "short_probability": 0.65,
            },
        }

    def test_valid_report_passes(self):
        result = self.evaluator.evaluate(self.report)

        self.assertTrue(result["passed"])
        self.assertEqual(result["failed_checks"], [])

    def test_missing_research_answer_fails(self):
        self.report["research"]["findings"] = ""

        result = self.evaluator.evaluate(self.report)

        self.assertFalse(result["passed"])
        self.assertIn(
            "research_answer_present",
            result["failed_checks"],
        )

    def test_inconsistent_evidence_count_fails(self):
        self.report["research"]["retrieved_chunks"] = 3

        result = self.evaluator.evaluate(self.report)

        self.assertFalse(result["passed"])

    def test_invalid_probability_fails(self):
        self.report["prediction"]["short_probability"] = 1.5

        result = self.evaluator.evaluate(self.report)

        self.assertFalse(result["passed"])

    def test_wrong_prediction_target_fails(self):
        self.report["prediction"]["prediction_target"] = "BUY"

        result = self.evaluator.evaluate(self.report)

        self.assertFalse(result["passed"])


    def test_missing_citation_fails(self):
        self.report["research"]["findings"] = (
            "Historical research evidence."
        )

        result = self.evaluator.evaluate(self.report)

        self.assertFalse(result["passed"])
        self.assertIn(
            "research_citations_present",
            result["failed_checks"],
        )

    def test_invented_citation_fails(self):
        self.report["research"]["findings"] = (
            "Historical research evidence. "
            "[source: invented.md, chunk: 9]"
        )

        result = self.evaluator.evaluate(self.report)

        self.assertFalse(result["passed"])
        self.assertIn(
            "research_citations_valid",
            result["failed_checks"],
        )

    def test_valid_citation_passes(self):
        result = self.evaluator.evaluate(self.report)

        self.assertTrue(result["passed"])
        self.assertTrue(
            result["checks"]["research_citations_valid"]
        )

    def test_missing_evidence_text_fails(self):
        self.report["research"]["evidence_details"] = []

        result = self.evaluator.evaluate(self.report)

        self.assertFalse(result["passed"])
        self.assertIn(
            "evidence_details_valid",
            result["failed_checks"],
        )



if __name__ == "__main__":
    unittest.main()