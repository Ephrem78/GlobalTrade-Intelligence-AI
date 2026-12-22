
import unittest
from unittest.mock import Mock

from globaltrade.agents.market_research_agent import (
    MarketResearchAgent,
)


class TestMarketResearchAgent(unittest.TestCase):

    def setUp(self):
        self.research_service = Mock()

        self.research_service.ask.return_value = {
            "answer": (
                "Historical research evidence. "
                "[source: research.md, chunk: 0]"
            ),
            "evidence": [
                "[source: research.md, chunk: 0]"
            ],
            "evidence_details": [
                {
                    "source": "research.md",
                    "chunk_index": 0,
                    "text": "Historical research evidence.",
                }
            ],
            "retrieved_chunks": 1,
        }

        self.prediction_function = Mock(
            return_value={
                "instrument": "XAU/USD",
                "model": "TCN",
                "prediction_target": "SHORT profitable outcome",
                "short_probability": 0.65,
                "short_probability_percent": 65.0,
                "signal_time": "2026-12-20T10:00:00Z",
                "data_source": "Dukascopy historical data",
            }
        )

        self.agent = MarketResearchAgent(
            research_service=self.research_service,
            prediction_function=self.prediction_function,
        )

    def test_agent_runs_both_tools(self):
        result = self.agent.run(
            "Analyze the available gold market evidence."
        )

        self.assertEqual(
            result["execution_mode"],
            "read_only",
        )

        self.assertIn("research", result["results"])
        self.assertIn("prediction", result["results"])

        self.research_service.ask.assert_called_once()
        self.prediction_function.assert_called_once()

    def test_agent_can_run_research_only(self):
        result = self.agent.run(
            "What does the research show?",
            requested_tools=["research"],
        )

        self.assertIn("research", result["results"])
        self.assertNotIn("prediction", result["results"])

        self.prediction_function.assert_not_called()

    def test_agent_rejects_unauthorized_tool(self):
        restricted_agent = MarketResearchAgent(
            research_service=self.research_service,
            prediction_function=self.prediction_function,
            allowed_tools=["research"],
        )

        with self.assertRaises(PermissionError):
            restricted_agent.run(
                "Analyze gold.",
                requested_tools=["prediction"],
            )

        self.prediction_function.assert_not_called()

    def test_agent_records_successful_tool_calls(self):
        result = self.agent.run("Analyze gold.")

        records = result["audit_records"]

        self.assertEqual(len(records), 2)

        for record in records:
            self.assertEqual(record["status"], "success")
            self.assertIn("duration_ms", record)
            self.assertEqual(
                record["run_id"],
                result["run_id"],
            )

    def test_agent_records_failed_tool_calls(self):
        self.research_service.ask.side_effect = (
            RuntimeError("Database connection failed")
        )

        result = self.agent.run(
            "What does the research show?",
            requested_tools=["research"],
        )

        research_result = result["results"]["research"]

        self.assertEqual(research_result["status"], "failed")

        self.assertEqual(
            result["audit_records"][0]["error_type"],
            "RuntimeError",
        )

    def test_agent_rejects_invalid_question(self):
        with self.assertRaises(ValueError):
            self.agent.run("")

        self.research_service.ask.assert_not_called()
        self.prediction_function.assert_not_called()

    def test_agent_rejects_unknown_tool(self):
        with self.assertRaises(ValueError):
            self.agent.run(
                "Analyze gold.",
                requested_tools=["unknown"],
            )

        self.research_service.ask.assert_not_called()
        self.prediction_function.assert_not_called()

    def test_agent_rejects_duplicate_tools(self):
        with self.assertRaises(ValueError):
            self.agent.run(
                "Analyze gold.",
                requested_tools=["research", "research"],
            )

        self.research_service.ask.assert_not_called()

    def test_agent_rejects_entire_request_before_execution(self):
        restricted_agent = MarketResearchAgent(
            research_service=self.research_service,
            prediction_function=self.prediction_function,
            allowed_tools=["research"],
        )

        with self.assertRaises(PermissionError):
            restricted_agent.run(
                "Analyze gold.",
                requested_tools=["research", "prediction"],
            )

        # Neither tool should execute.
        self.research_service.ask.assert_not_called()
        self.prediction_function.assert_not_called()

    def test_agent_generates_structured_report(self):
        result = self.agent.run(
            "Analyze the available gold market evidence."
        )

        report = result["report"]

        self.assertEqual(report["market"], "XAU/USD")

        self.assertEqual(
            report["research"]["status"],
            "success",
        )

        self.assertEqual(
            report["research"]["findings"],
            (
                "Historical research evidence. "
                "[source: research.md, chunk: 0]"
            ),
        )

        self.assertEqual(
            report["prediction"]["short_probability"],
            0.65,
        )

        self.assertEqual(
            report["prediction"]["status"],
            "success",
        )

        self.assertTrue(report["limitations"])

    def test_agent_evaluates_its_report(self):
        result = self.agent.run(
            "Analyze gold market evidence."
        )

        self.assertIn("evaluation", result)
        self.assertTrue(result["evaluation"]["passed"])
        self.assertEqual(
            result["evaluation"]["failed_checks"],
            [],
        )

    def test_agent_integrates_grounding_evaluator(self):
        grounding_evaluator = Mock()

        expected_result = {
            "status": "completed",
            "passed": True,
            "claims": [
                {
                    "claim": "Historical research evidence.",
                    "citation": (
                        "[source: research.md, chunk: 0]"
                    ),
                    "verdict": "supported",
                    "reason": "Supported by retrieved evidence.",
                }
            ],
        }

        grounding_evaluator.evaluate.return_value = (
            expected_result
        )

        agent = MarketResearchAgent(
            research_service=self.research_service,
            prediction_function=self.prediction_function,
            grounding_evaluator=grounding_evaluator,
        )

        result = agent.run(
            "Analyze the available gold market evidence."
        )

        grounding_evaluator.evaluate.assert_called_once_with(
            result["report"]["research"]
        )

        self.assertEqual(
            result["grounding_evaluation"],
            expected_result,
        )

        self.assertTrue(
            result["evaluation"]["passed"]
        )


if __name__ == "__main__":
    unittest.main()
