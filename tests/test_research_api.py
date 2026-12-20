import unittest
from unittest.mock import Mock

from fastapi.testclient import TestClient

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


if __name__ == "__main__":
    unittest.main()
