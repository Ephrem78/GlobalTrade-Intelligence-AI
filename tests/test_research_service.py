
import unittest
import json
from types import SimpleNamespace
from unittest.mock import Mock

from globaltrade.services.research_service import ResearchService


class TestResearchService(unittest.TestCase):

    def setUp(self):
        self.service = ResearchService.__new__(ResearchService)

        self.service.ollama_url = "http://localhost:11434"
        self.service.qdrant_url = "http://localhost:6333"
        self.service.embedding_model = "nomic-embed-text"
        self.service.chat_model = "qwen2.5:3b"
        self.service.collection_name = "globaltrade_research"

        self.service.top_k = 4
        self.service.min_retrieval_score = 0.45

    def create_chunk(self, source, chunk_index, text):
        return SimpleNamespace(
            payload={
                "source": source,
                "chunk_index": chunk_index,
                "text": text,
            }
        )

    def mock_json_response(self, claims):
        return {
            "message": {
                "content": json.dumps({
                    "claims": claims
                })
            }
        }

    def test_no_relevant_research_returns_empty_evidence(self):
        result = self.service.generate_answer(
            "What is the market outlook?",
            [],
        )

        self.assertEqual(result["retrieved_chunks"], 0)
        self.assertEqual(result["evidence"], [])
        self.assertEqual(result["evidence_details"], [])
        self.assertEqual(result["claims"], [])
        self.assertEqual(result["generation_status"], "no_evidence")
        self.assertIn(
            "could not find relevant research evidence",
            result["answer"],
        )

    def test_retrieval_filters_malformed_records(self):
        valid_point = SimpleNamespace(
            payload={
                "source": "research.md",
                "chunk_index": 0,
                "text": "Historical research evidence.",
            },
            score=0.85,
        )

        invalid_point = SimpleNamespace(
            payload={
                "source": "research.md",
                "text": "Missing chunk index.",
            },
            score=0.90,
        )

        self.service.qdrant_client = Mock()

        self.service.qdrant_client.query_points.return_value = (
            SimpleNamespace(
                points=[invalid_point, valid_point]
            )
        )

        self.service.create_embedding = Mock(
            return_value=[0.1, 0.2]
        )

        results = self.service.retrieve_research(
            "What does the research say?"
        )

        self.assertEqual(len(results), 1)
        self.assertIs(results[0], valid_point)

    def test_low_retrieval_score_returns_no_evidence(self):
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

    def test_structured_answer_renders_valid_citation(self):
        chunk = self.create_chunk(
            "research.md",
            2,
            "The historical win rate was 55.28%.",
        )

        self.service.post_json = Mock(
            return_value=self.mock_json_response([
                {
                    "text": (
                        "The historical win rate was 55.28%."
                    ),
                    "evidence_refs": [
                        {
                            "source": "research.md",
                            "chunk_index": 2,
                        }
                    ],
                }
            ])
        )

        result = self.service.generate_answer(
            "What was the historical win rate?",
            [chunk],
        )

        citation = "[source: research.md, chunk: 2]"

        self.assertIn("55.28%", result["answer"])
        self.assertIn(citation, result["answer"])
        self.assertEqual(result["retrieved_chunks"], 1)
        self.assertEqual(result["generation_status"], "completed")
        self.assertEqual(len(result["claims"]), 1)
        self.assertEqual(
            result["claims"][0]["citation_status"],
            "referenced",
        )
        self.assertEqual(
            result["claims"][0]["evidence_refs"],
            [
                {
                    "source": "research.md",
                    "chunk_index": 2,
                }
            ],
        )
        self.assertEqual(
            self.service.post_json.call_count,
            1,
        )

    def test_fabricated_evidence_reference_is_rejected(self):
        chunk = self.create_chunk(
            "research.md",
            2,
            "The historical win rate was 55.28%.",
        )

        self.service.post_json = Mock(
            return_value=self.mock_json_response([
                {
                    "text": (
                        "The historical win rate was 55.28%."
                    ),
                    "evidence_refs": [
                        {
                            "source": "invented.md",
                            "chunk_index": 9,
                        }
                    ],
                }
            ])
        )

        result = self.service.generate_answer(
            "What was the historical win rate?",
            [chunk],
        )

        self.assertNotIn(
            "[source: invented.md, chunk: 9]",
            result["answer"],
        )
        self.assertNotIn(
            "[source: research.md, chunk: 2]",
            result["answer"],
        )
        self.assertEqual(
            result["claims"][0]["evidence_refs"],
            [],
        )
        self.assertEqual(
            result["claims"][0]["citation_status"],
            "unreferenced",
        )
        self.assertIn("UNVERIFIED", result["answer"])

    def test_malformed_json_fails_safely(self):
        chunk = self.create_chunk(
            "research.md",
            2,
            "The historical win rate was 55.28%.",
        )

        self.service.post_json = Mock(
            return_value={
                "message": {
                    "content": "This is not valid JSON."
                }
            }
        )

        result = self.service.generate_answer(
            "What was the historical win rate?",
            [chunk],
        )

        self.assertEqual(
            result["generation_status"],
            "invalid_structured_output",
        )
        self.assertEqual(result["claims"], [])
        self.assertEqual(result["retrieved_chunks"], 1)
        self.assertIn(
            "valid structured JSON",
            result["answer"],
        )

    def test_multiple_claims_can_reference_different_chunks(self):
        chunk_one = self.create_chunk(
            "strategy.md",
            1,
            "The historical win rate was 55.28%.",
        )

        chunk_two = self.create_chunk(
            "strategy.md",
            2,
            "The historical profit factor was 1.5781.",
        )

        self.service.post_json = Mock(
            return_value=self.mock_json_response([
                {
                    "text": (
                        "The historical win rate was 55.28%."
                    ),
                    "evidence_refs": [
                        {
                            "source": "strategy.md",
                            "chunk_index": 1,
                        }
                    ],
                },
                {
                    "text": (
                        "The historical profit factor was 1.5781."
                    ),
                    "evidence_refs": [
                        {
                            "source": "strategy.md",
                            "chunk_index": 2,
                        }
                    ],
                },
            ])
        )

        result = self.service.generate_answer(
            "Explain the historical strategy performance.",
            [chunk_one, chunk_two],
        )

        self.assertEqual(len(result["claims"]), 2)

        self.assertIn(
            "[source: strategy.md, chunk: 1]",
            result["answer"],
        )

        self.assertIn(
            "[source: strategy.md, chunk: 2]",
            result["answer"],
        )

        self.assertEqual(
            result["claims"][0]["evidence_refs"],
            [
                {
                    "source": "strategy.md",
                    "chunk_index": 1,
                }
            ],
        )

        self.assertEqual(
            result["claims"][1]["evidence_refs"],
            [
                {
                    "source": "strategy.md",
                    "chunk_index": 2,
                }
            ],
        )

    def test_claim_without_evidence_reference_remains_unverified(self):
        chunk = self.create_chunk(
            "research.md",
            2,
            "The historical win rate was 55.28%.",
        )

        self.service.post_json = Mock(
            return_value=self.mock_json_response([
                {
                    "text": (
                        "The current prediction is supported "
                        "by historical evidence."
                    ),
                    "evidence_refs": [],
                }
            ])
        )

        result = self.service.generate_answer(
            "Is the current prediction supported?",
            [chunk],
        )

        self.assertEqual(len(result["claims"]), 1)
        self.assertEqual(
            result["claims"][0]["citation_status"],
            "unreferenced",
        )
        self.assertEqual(
            result["claims"][0]["evidence_refs"],
            [],
        )
        self.assertIn("UNVERIFIED", result["answer"])
        self.assertNotIn(
            "[source: research.md, chunk: 2]",
            result["answer"],
        )


if __name__ == "__main__":
    unittest.main()
