
import unittest
from unittest.mock import Mock

from globaltrade.agents.market_research_agent import (
    MarketResearchAgent,
)
from globaltrade.decision.model_readiness import (
    ModelReadinessGate,
)
from globaltrade.decision.signal_review_engine import (
    SignalReviewEngine,
)
from globaltrade.decision.signal_review_service import (
    SignalReviewService,
)


class TestSignalReviewService(unittest.TestCase):

    def setUp(self):
        research_service = Mock()
        research_service.ask.return_value = {
            "answer": (
                "Historical research evidence. "
                "[source: research.md, chunk: 0]"
            ),
            "claims": [],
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

        prediction_function = Mock(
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

        grounding_evaluator = Mock()
        grounding_evaluator.evaluate.return_value = {
            "status": "completed",
            "passed": True,
            "claims": [],
        }

        research_agent = MarketResearchAgent(
            research_service=research_service,
            prediction_function=prediction_function,
            grounding_evaluator=grounding_evaluator,
        )

        self.service = SignalReviewService(
            market_research_agent=research_agent,
            model_readiness_gate=ModelReadinessGate(),
            signal_review_engine=SignalReviewEngine(),
        )

        self.model_checks = {
            name: True
            for name in ModelReadinessGate.REQUIRED_CHECKS
        }

    def test_integrates_market_research_and_signal_review(self):
        result = self.service.review(
            "Review the XAU/USD SHORT signal.",
            self.model_checks,
        )

        self.assertEqual(
            result["signal_review"]["decision"],
            "ACCEPT",
        )

        self.assertTrue(
            result["signal_review"][
                "eligible_for_paper_trading_evaluation"
            ]
        )

        self.assertEqual(
            result["market_research"]["agent"],
            "market_research_agent",
        )

        self.assertEqual(
            result["execution_mode"],
            "read_only",
        )

        self.assertEqual(
            result["run_id"],
            result["market_research"]["run_id"],
        )

    def test_unready_model_cannot_be_accepted(self):
        checks = self.model_checks.copy()
        checks["execution_costs_accounted"] = False

        result = self.service.review(
            "Review the XAU/USD SHORT signal.",
            checks,
        )

        self.assertEqual(
            result["signal_review"]["decision"],
            "REJECT",
        )

    def test_missing_model_check_prevents_acceptance(self):
        checks = self.model_checks.copy()
        del checks["model_and_features_saved"]

        result = self.service.review(
            "Review the XAU/USD SHORT signal.",
            checks,
        )

        self.assertEqual(
            result["signal_review"]["decision"],
            "INSUFFICIENT_EVIDENCE",
        )


if __name__ == "__main__":
    unittest.main()
