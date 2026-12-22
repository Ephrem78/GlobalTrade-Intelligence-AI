import unittest
from unittest.mock import Mock, patch

from fastapi.testclient import TestClient

from globaltrade.agents.market_research_agent import (
    MarketResearchAgent,
)
from globaltrade.api import app


class TestResearchAPI(unittest.TestCase):

    def setUp(self):
        # Create a fake research service.
        self.research_service = Mock()

        # Define the response returned by the fake service.
        self.research_service.ask.return_value = {
            "answer": "Historical research evidence supports this answer.",
            "evidence": [
                "[source: research.md, chunk: 2]"
            ],
            "retrieved_chunks": 1,
        }

        # Create a test client without starting the real application lifespan.
        self.client = TestClient(
            app,
            raise_server_exceptions=True,
        )

        # Inject the fake service into the application state.
        self.client.app.state.research_service = (
            self.research_service
        )

                # Create a fake prediction function.
        self.prediction_function = Mock(
            return_value={
                "instrument": "XAU/USD",
                "short_probability": 0.65,
            }
        )

        # Create a fake grounding evaluator.
        self.grounding_evaluator = Mock()

        self.grounding_evaluator.evaluate.return_value = {
            "status": "completed",
            "passed": True,
            "claims": [
                {
                    "claim": "Historical research evidence supports this answer.",
                    "citation": "[source: research.md, chunk: 2]",
                    "verdict": "supported",
                    "reason": "Supported by retrieved evidence.",
                }
            ],
        }

        # Create the agent using the fake dependencies.
        self.agent = MarketResearchAgent(
            research_service=self.research_service,
            prediction_function=self.prediction_function,
            grounding_evaluator=self.grounding_evaluator,
        )

        # Inject the agent into application state.
        self.client.app.state.market_research_agent = (
            self.agent
        )

    def tearDown(self):
        self.client.close()

    def test_research_endpoint_returns_answer(self):
        response = self.client.post(
            "/research/ask",
            json={
                "question": "What does the research show?"
            },
        )

        self.assertEqual(response.status_code, 200)

        data = response.json()

        self.assertEqual(
            data["answer"],
            "Historical research evidence supports this answer.",
        )

        self.assertEqual(data["retrieved_chunks"], 1)

        self.assertEqual(
            data["evidence"],
            ["[source: research.md, chunk: 2]"],
        )

        self.research_service.ask.assert_called_once_with(
            "What does the research show?"
        )

    def test_research_endpoint_rejects_short_question(self):
        response = self.client.post(
            "/research/ask",
            json={"question": "a"},
        )

        self.assertEqual(response.status_code, 422)

        self.research_service.ask.assert_not_called()

    def test_research_endpoint_handles_service_failure(self):
        # Simulate a failure inside the research service.
        self.research_service.ask.side_effect = (
            RuntimeError("Qdrant connection failed")
        )

        response = self.client.post(
            "/research/ask",
            json={
                "question": "What does the research show?"
            },
        )

        # The API should return a service-unavailable response.
        self.assertEqual(response.status_code, 503)

        # Internal error details should not reach the client.
        self.assertEqual(
            response.json()["detail"],
            "Research service is temporarily unavailable.",
        )

    def test_agent_endpoint_runs_both_tools(self):
        response = self.client.post(
            "/agent/market-research",
            json={
                "question": "Analyze the available gold evidence.",
                "requested_tools": [
                    "research",
                    "prediction",
                ],
            },
        )

        self.assertEqual(response.status_code, 200)

        data = response.json()

        self.assertEqual(
            data["execution_mode"],
            "read_only",
        )

        self.assertIn("research", data["results"])
        self.assertIn("prediction", data["results"])

        self.research_service.ask.assert_called_once()
        self.prediction_function.assert_called_once()

    def test_agent_endpoint_runs_research_only(self):
        response = self.client.post(
            "/agent/market-research",
            json={
                "question": "What does the research show?",
                "requested_tools": ["research"],
            },
        )

        self.assertEqual(response.status_code, 200)

        data = response.json()

        self.assertIn("research", data["results"])
        self.assertNotIn("prediction", data["results"])

        self.prediction_function.assert_not_called()

    def test_agent_endpoint_rejects_unauthorized_tool(self):
        restricted_agent = MarketResearchAgent(
            research_service=self.research_service,
            prediction_function=self.prediction_function,
            allowed_tools=["research"],
        )

        self.client.app.state.market_research_agent = (
            restricted_agent
        )

        response = self.client.post(
            "/agent/market-research",
            json={
                "question": "Analyze gold.",
                "requested_tools": ["prediction"],
            },
        )

        self.assertEqual(response.status_code, 403)

        self.prediction_function.assert_not_called()

    def test_agent_endpoint_rejects_short_question(self):
        response = self.client.post(
            "/agent/market-research",
            json={
                "question": "a",
            },
        )

        self.assertEqual(response.status_code, 422)

        self.research_service.ask.assert_not_called()
        self.prediction_function.assert_not_called()

    def test_agent_endpoint_returns_grounding_evaluation(self):
        response = self.client.post(
            "/agent/market-research",
            json={
                "question": "Analyze the available gold evidence.",
                "requested_tools": ["research"],
            },
        )

        self.assertEqual(response.status_code, 200)

        data = response.json()

        self.assertEqual(
            data["grounding_evaluation"]["status"],
            "completed",
        )

        self.assertTrue(
            data["grounding_evaluation"]["passed"]
        )

        self.assertEqual(
            data["grounding_evaluation"]["claims"][0]["verdict"],
            "supported",
        )

        self.grounding_evaluator.evaluate.assert_called_once()

    def test_live_prediction_endpoint_reuses_loaded_model(self):
        # Create a fake model representing the model loaded at startup.
        loaded_model = Mock()

        # Inject the model into application state.
        self.client.app.state.tcn_model = loaded_model

        # Replace live inference with a controlled fake function.
        with patch(
            "globaltrade.api.generate_live_prediction"
        ) as prediction_mock:

            prediction_mock.return_value = {
                "instrument": "XAU/USD",
                "model": "TCN",
                "short_probability": 0.44,
                "short_probability_percent": 44.0,
                "data_source": "Vantage MT5",
            }

            # Send an HTTP request to the live prediction endpoint.
            response = self.client.get("/predict/live")

        # Verify that the API returned a successful response.
        self.assertEqual(response.status_code, 200)

        # Verify that the prediction result reached the client.
        self.assertEqual(
            response.json()["instrument"],
            "XAU/USD",
        )

        # Verify that the existing model was passed to inference.
        prediction_mock.assert_called_once_with(
            model=loaded_model
        )

    def test_live_prediction_endpoint_handles_failure(self):
        # Replace live inference with a function that simulates failure.
        with patch(
            "globaltrade.api.generate_live_prediction"
        ) as prediction_mock:

            prediction_mock.side_effect = RuntimeError(
                "MT5 connection failed"
            )

            # Send an HTTP request to the live prediction endpoint.
            response = self.client.get("/predict/live")

        # Verify that the API reports temporary unavailability.
        self.assertEqual(response.status_code, 503)

        # Verify that internal error details are not exposed.
        self.assertEqual(
            response.json()["detail"],
            "Live prediction is temporarily unavailable.",
        )


if __name__ == "__main__":
    unittest.main()
