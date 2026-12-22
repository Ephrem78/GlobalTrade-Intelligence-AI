import unittest
from types import SimpleNamespace
from unittest.mock import Mock

from globaltrade.services.research_service import ResearchService


class TestResearchService(unittest.TestCase):

    def setUp(self):
        # Create the service without opening real connections.
        self.service = ResearchService.__new__(ResearchService)

        # Configure the service manually.
        self.service.ollama_url = "http://localhost:11434"
        self.service.qdrant_url = "http://localhost:6333"
        self.service.embedding_model = "nomic-embed-text"
        self.service.chat_model = "qwen2.5:3b"
        self.service.collection_name = "globaltrade_research"

        # Configure retrieval settings.
        self.service.top_k = 4
        self.service.min_retrieval_score = 0.45

    def test_no_relevant_research_returns_empty_evidence(self):
        # Ask the service to generate an answer without evidence.
        result = self.service.generate_answer(
            "What is the market outlook?",
            [],
        )

        # Check that the service does not invent an answer.
        self.assertEqual(result["retrieved_chunks"], 0)
        self.assertEqual(result["evidence"], [])
        self.assertEqual(result["evidence_details"], [])
        self.assertIn(
            "could not find relevant research evidence",
            result["answer"],
        )

    def test_retrieval_filters_malformed_records(self):
        # Create one valid research record.
        valid_point = SimpleNamespace(
            payload={
                "source": "research.md",
                "chunk_index": 0,
                "text": "Historical research evidence.",
            },
            score=0.85,
        )

        # Create one malformed research record.
        invalid_point = SimpleNamespace(
            payload={
                "source": "research.md",
                "text": "Missing chunk index.",
            },
            score=0.90,
        )

        # Mock the Qdrant response.
        self.service.qdrant_client = Mock()

        self.service.qdrant_client.query_points.return_value = (
            SimpleNamespace(
                points=[invalid_point, valid_point]
            )
        )

        # Avoid calling the real embedding model.
        self.service.create_embedding = Mock(
            return_value=[0.1, 0.2]
        )

        results = self.service.retrieve_research(
            "What does the research say?"
        )

        # Only the valid record should be returned.
        self.assertEqual(len(results), 1)
        self.assertIs(results[0], valid_point)

    def test_low_retrieval_score_returns_no_evidence(self):
        # Create a valid record with a low relevance score.
        point = SimpleNamespace(
            payload={
                "source": "research.md",
                "chunk_index": 0,
                "text": "Unrelated research.",
            },
            score=0.20,
        )

        self.service.qdrant_client = Mock()

        self.service.qdrant_client.query_points.return_value = (
            SimpleNamespace(points=[point])
        )

        self.service.create_embedding = Mock(
            return_value=[0.1, 0.2]
        )

        results = self.service.retrieve_research(
            "What is the research about?"
        )

        self.assertEqual(results, [])

    def test_answer_returns_evidence_metadata(self):
        # Create one retrieved research record.
        chunk = SimpleNamespace(
            payload={
                "source": "research.md",
                "chunk_index": 2,
                "text": "The historical win rate was 55.28%.",
            }
        )

        # Mock Ollama's answer.
        self.service.post_json = Mock(
            return_value={
                "message": {
                    "content": (
                        "The historical win rate was 55.28%."
                    )
                }
            }
        )

        result = self.service.generate_answer(
            "What was the historical win rate?",
            [chunk],
        )

        # Check the returned answer and evidence.
        self.assertIn("55.28%", result["answer"])
        self.assertEqual(result["retrieved_chunks"], 1)

        self.assertEqual(
            result["evidence"],
            ["[source: research.md, chunk: 2]"],
        )

        # The model did not generate an inline citation.
        self.assertIn(
            "did not generate inline citations",
            result["answer"],
        )

        self.assertEqual(
            result["evidence_details"],
            [
                {
                    "source": "research.md",
                    "chunk_index": 2,
                    "text": "The historical win rate was 55.28%.",
                }
            ],
        )


if __name__ == "__main__":
    unittest.main()
