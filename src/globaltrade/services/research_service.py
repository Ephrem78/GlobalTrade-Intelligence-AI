import json
import os
import re
from urllib.request import Request, urlopen

from qdrant_client import QdrantClient


class ResearchService:
    """
    Handles research retrieval and answer generation.

    This service can be called by FastAPI, the CLI,
    or future AI agents.
    """

    def __init__(self):
        self.ollama_url = os.getenv(
            "GLOBALTRADE_OLLAMA_URL",
            "http://localhost:11434",
        )

        self.qdrant_url = os.getenv(
            "GLOBALTRADE_QDRANT_URL",
            "http://localhost:6333",
        )

        self.embedding_model = "nomic-embed-text"
        self.chat_model = "qwen2.5:3b"
        self.collection_name = "globaltrade_research"

        self.top_k = 4
        self.min_retrieval_score = 0.45

        # Create one reusable Qdrant client.
        self.qdrant_client = QdrantClient(
            url=self.qdrant_url
        )

    def post_json(self, url, payload):
        body = json.dumps(payload).encode("utf-8")

        request = Request(
            url,
            data=body,
            headers={
                "Content-Type": "application/json"
            },
            method="POST",
        )

        with urlopen(request, timeout=180) as response:
            return json.loads(
                response.read().decode("utf-8")
            )

    def create_embedding(self, question):
        result = self.post_json(
            f"{self.ollama_url}/api/embed",
            {
                "model": self.embedding_model,
                "input": question,
            },
        )

        return result["embeddings"][0]

    def retrieve_research(self, question):
        vector = self.create_embedding(question)

        results = self.qdrant_client.query_points(
            collection_name=self.collection_name,
            query=vector,
            limit=self.top_k,
            with_payload=True,
        )

        valid_chunks = []

        for point in results.points:
            payload = point.payload or {}

            required_fields = [
                "source",
                "chunk_index",
                "text",
            ]

            if all(
                field in payload
                for field in required_fields
            ):
                valid_chunks.append(point)

        if not valid_chunks:
            return []

        best_score = max(
            chunk.score for chunk in valid_chunks
        )

        if best_score < self.min_retrieval_score:
            return []

        return valid_chunks

    def generate_answer(self, question, retrieved_chunks):
        if not retrieved_chunks:
            return {
                "answer": (
                    "I could not find relevant "
                    "research evidence."
                ),
                "evidence_details": [],
                "evidence": [],
                "retrieved_chunks": 0,
            }

        context_parts = []
        allowed_citations = set()
        evidence_references = []
        evidence_details = []

        for chunk in retrieved_chunks:
            payload = chunk.payload

            evidence_details.append({
                "source": payload["source"],
                "chunk_index": payload["chunk_index"],
                "text": payload["text"],
            })

            source = payload["source"]
            chunk_index = payload["chunk_index"]

            citation = (
                f"[source: {source}, "
                f"chunk: {chunk_index}]"
            )

            allowed_citations.add(citation)
            evidence_references.append(citation)

            context_parts.append(
                f"""
                    SOURCE: {source}
                    CHUNK: {chunk_index}
                    CITATION: {citation}
                    CONTENT:{payload['text']}
                """
            )

        context = "\n".join(context_parts)

        system_prompt = """
You are the research assistant for GlobalTrade Intelligence AI.

Answer using ONLY the supplied research context.

STRICT ACCURACY RULES:

1. Never invent facts, numbers, dates, or conclusions.
2. Never claim that a model passed an acceptance criterion
   unless the context explicitly confirms that it passed.
3. Distinguish model-comparison results from market-data
   and execution-cost research.
4. Do not attribute TCN model results to Vantage MT5 data
   unless the source explicitly makes that connection.
5. Clearly distinguish historical backtest results from
   live predictions and forward paper-trading results.
6. If evidence is insufficient, explicitly say so.
7. Do not turn a research candidate into a production-approved
   model.
8. Explain important limitations and validation requirements.
9. Cite factual paragraphs using the exact supplied citations.
10. Do not provide unsupported trading recommendations.
11. Never use historical backtest metrics to answer questions
    about live trading performance.
12. If evidence is missing, say:
    "The available research does not establish this."
13. Never invent citations.
14. Do not make claims without supporting evidence.

Be precise, conservative, and evidence-based.
"""

        user_prompt = f"""
QUESTION:
{question}

RETRIEVED RESEARCH:
{context}

Write a clear answer using the supplied evidence.

CITATION REQUIREMENTS:
- Cite factual paragraphs using the exact citation provided.
- Put citations immediately after supporting claims.
- Never invent filenames or chunk numbers.
- If evidence is insufficient, explain what is missing.
"""

        result = self.post_json(
            f"{self.ollama_url}/api/chat",
            {
                "model": self.chat_model,
                "messages": [
                    {
                        "role": "system",
                        "content": system_prompt,
                    },
                    {
                        "role": "user",
                        "content": user_prompt,
                    },
                ],
                "stream": False,
                "options": {
                    "temperature": 0.2,
                },
            },
        )

        answer = result["message"]["content"]

        citations = re.findall(
            r"\[source: [^\]]+\]",
            answer,
        )

        invalid_citations = [
            citation
            for citation in citations
            if citation not in allowed_citations
        ]

        if invalid_citations:
            answer += (
                "\n\nWARNING: The answer contains citations "
                "that do not match retrieved evidence."
            )

        if not citations:
            answer += (
                "\n\nNOTE: The language model did not "
                "generate inline citations."
            )

        return {
            "answer": answer,
            "evidence": evidence_references,
            "evidence_details": evidence_details,
            "retrieved_chunks": len(retrieved_chunks),
        }

    def ask(self, question):
        chunks = self.retrieve_research(question)

        return self.generate_answer(
            question,
            chunks,
        )
