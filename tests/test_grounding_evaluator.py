
import unittest

from unittest.mock import Mock

from globaltrade.agents.grounding_evaluator import (
    GroundingEvaluator,
)


class TestGroundingEvaluator(unittest.TestCase):

    def setUp(self):
        self.judge = Mock()

        self.evaluator = GroundingEvaluator(
            judge_function=self.judge,
        )

        self.research = {
            "status": "success",
            "findings": (
                "The historical win rate was 55%. "
                "[source: research.md, chunk: 0]"
            ),
            "evidence_details": [
                {
                    "source": "research.md",
                    "chunk_index": 0,
                    "text": (
                        "The historical win rate was 55%."
                    ),
                }
            ],
        }

    def test_supported_claim_passes(self):
        self.judge.return_value = {
            "claims": [
                {
                    "claim": (
                        "The historical win rate was 55%."
                    ),
                    "citation": (
                        "[source: research.md, chunk: 0]"
                    ),
                    "verdict": "supported",
                    "reason": "The evidence states 55%.",
                }
            ]
        }

        result = self.evaluator.evaluate(
            self.research
        )

        self.assertEqual(
            result["status"],
            "completed",
        )
        self.assertTrue(result["passed"])

    def test_contradicted_claim_fails(self):
        self.judge.return_value = {
            "claims": [
                {
                    "claim": (
                        "The historical win rate was 60%."
                    ),
                    "citation": (
                        "[source: research.md, chunk: 0]"
                    ),
                    "verdict": "contradicted",
                    "reason": "The evidence states 55%.",
                }
            ]
        }

        result = self.evaluator.evaluate(
            self.research
        )

        self.assertFalse(result["passed"])

    def test_insufficient_claim_fails(self):
        self.judge.return_value = {
            "claims": [
                {
                    "claim": (
                        "Gold will rise tomorrow."
                    ),
                    "citation": (
                        "[source: research.md, chunk: 0]"
                    ),
                    "verdict": "insufficient",
                    "reason": (
                        "Historical evidence cannot "
                        "establish tomorrow's price."
                    ),
                }
            ]
        }

        result = self.evaluator.evaluate(
            self.research
        )

        self.assertFalse(result["passed"])

    def test_missing_citation_becomes_insufficient(self):
        self.judge.return_value = {
            "claims": [
                {
                    "claim": "Gold will rise tomorrow.",
                    "citation": None,
                    "verdict": "supported",
                    "reason": "No citation supplied.",
                }
            ]
        }

        result = self.evaluator.evaluate(
            self.research
        )

        self.assertFalse(result["passed"])
        self.assertEqual(
            result["claims"][0]["verdict"],
            "insufficient",
        )

    def test_unknown_citation_is_rejected(self):
        self.judge.return_value = {
            "claims": [
                {
                    "claim": "The win rate was 55%.",
                    "citation": (
                        "[source: invented.md, chunk: 9]"
                    ),
                    "verdict": "supported",
                    "reason": "Claim appears supported.",
                }
            ]
        }

        result = self.evaluator.evaluate(
            self.research
        )

        self.assertEqual(result["status"], "error")
        self.assertIsNone(result["passed"])
        self.assertEqual(
            result["error_type"],
            "ValueError",
        )

    def test_citation_not_present_in_answer_is_rejected(self):
        # Add a second valid retrieved evidence chunk.
        self.research["evidence_details"].append(
            {
                "source": "research.md",
                "chunk_index": 3,
                "text": "Another historical market finding.",
            }
        )

        # The judge cites chunk 3, but the original answer
        # only cites chunk 0.
        self.judge.return_value = {
            "claims": [
                {
                    "claim": "The historical win rate was 55%.",
                    "citation": (
                        "[source: research.md, chunk: 3]"
                    ),
                    "verdict": "supported",
                    "reason": "The retrieved evidence supports it.",
                }
            ]
        }

        result = self.evaluator.evaluate(
            self.research
        )

        self.assertEqual(result["status"], "error")
        self.assertIsNone(result["passed"])
        self.assertEqual(
            result["error_type"],
            "ValueError",
        )

    def test_malformed_judge_response_is_handled(self):
        self.judge.return_value = {
            "unexpected": []
        }

        result = self.evaluator.evaluate(
            self.research
        )

        self.assertEqual(result["status"], "error")
        self.assertIsNone(result["passed"])

    def test_failed_research_is_not_applicable(self):
        self.research["status"] = "failed"

        result = self.evaluator.evaluate(
            self.research
        )

        self.assertEqual(
            result["status"],
            "not_applicable",
        )
        self.assertIsNone(result["passed"])
        self.judge.assert_not_called()

    def test_empty_evidence_is_insufficient(self):
        self.research["evidence_details"] = []

        result = self.evaluator.evaluate(
            self.research
        )

        self.assertEqual(
            result["status"],
            "insufficient_input",
        )
        self.assertFalse(result["passed"])
        self.judge.assert_not_called()


if __name__ == "__main__":
    unittest.main()
