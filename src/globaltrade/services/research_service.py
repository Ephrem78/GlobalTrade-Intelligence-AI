
import json
import os
from urllib.request import Request, urlopen

from qdrant_client import QdrantClient


class ResearchService:
    """
    Handles research retrieval and structured answer generation.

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
                "claims": [],
                "generation_status": "no_evidence",
            }

        evidence_references = []
        evidence_details = []
        evidence_lookup = {}

        for chunk in retrieved_chunks:
            payload = chunk.payload

            source = payload["source"]
            chunk_index = payload["chunk_index"]
            text = payload["text"]

            citation = (
                f"[source: {source}, "
                f"chunk: {chunk_index}]"
            )

            evidence_details.append({
                "source": source,
                "chunk_index": chunk_index,
                "text": text,
            })

            evidence_references.append(citation)

            evidence_lookup[
                (source, chunk_index)
            ] = citation

        context_parts = []

        for evidence in evidence_details:
            context_parts.append(
                f"""
SOURCE: {evidence['source']}
CHUNK: {evidence['chunk_index']}
CONTENT:
{evidence['text']}
"""
            )

        context = "\n".join(context_parts)

        system_prompt = """
You are the research assistant for
GlobalTrade Intelligence AI.

Answer using ONLY the supplied research evidence.

Return valid JSON with exactly this structure:

{
    "claims": [
        {
            "text": "A factual statement.",
            "evidence_refs": [
                {
                    "source": "filename",
                    "chunk_index": 0
                }
            ]
        }
    ]
}

STRICT ACCURACY RULES:

1. Never invent facts, numbers, dates, or conclusions.
2. Never claim that a model passed an acceptance criterion
   unless the evidence explicitly confirms it.
3. Distinguish model-comparison results from market-data
   and execution-cost research.
4. Never attribute TCN results to Vantage MT5 data unless
   the evidence explicitly makes that connection.
5. Distinguish historical backtests, current predictions,
   forward paper trading, and verified live performance.
6. If evidence is insufficient, say so explicitly.
7. Do not turn a research candidate into a production-approved
   model.
8. Explain important limitations and validation requirements
   only when the evidence supports those limitations.
9. Never invent evidence references.
10. Every factual claim must identify its supporting evidence.
11. Historical backtest metrics do not prove that an individual
    current prediction is correct.
12. A prediction probability is not proof of future profitability.
13. Historical strategy performance does not establish
    the correctness of a current individual signal.
14. Never provide unsupported trading recommendations.
15. Do not treat absence of evidence as proof of failure.
16. Do not combine different datasets or experiments.
17. Do not transfer acceptance criteria from one strategy
    to another without explicit evidence.

EVIDENCE RULES:

1. Use only source names and chunk indexes supplied
   in the retrieved research.
2. Each claim must reference the evidence that supports it.
3. A claim may reference multiple evidence chunks.
4. Different claims may reference different evidence chunks.
5. If no evidence supports a factual claim, do not invent
   a reference. State that the available research does
   not establish it.
6. Do not return Markdown or explanations outside the JSON.
7. Do not include citations in the claim text.
8. Return an empty evidence_refs list when no retrieved
   evidence supports a claim.

Be precise, conservative, and evidence-based.
"""

        user_prompt = f"""
QUESTION:
{question}

RETRIEVED RESEARCH:
{context}

Produce the JSON response.
"""

        try:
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
                    "format": "json",
                    "stream": False,
                    "options": {
                        "temperature": 0.2,
                    },
                },
            )

            raw_content = result["message"]["content"]
            structured_result = json.loads(raw_content)

        except (KeyError, TypeError, ValueError, json.JSONDecodeError):
            return {
                "answer": (
                    "Research generation failed because "
                    "the model did not return valid structured JSON."
                ),
                "evidence": evidence_references,
                "evidence_details": evidence_details,
                "retrieved_chunks": len(retrieved_chunks),
                "claims": [],
                "generation_status": "invalid_structured_output",
            }

        raw_claims = structured_result.get("claims")

        if not isinstance(raw_claims, list):
            return {
                "answer": (
                    "Research generation failed because "
                    "the structured response did not contain "
                    "a valid claims list."
                ),
                "evidence": evidence_references,
                "evidence_details": evidence_details,
                "retrieved_chunks": len(retrieved_chunks),
                "claims": [],
                "generation_status": "invalid_structured_output",
            }

        validated_claims = []
        rendered_claims = []

        for raw_claim in raw_claims:
            if not isinstance(raw_claim, dict):
                continue

            claim_text = raw_claim.get("text")
            proposed_refs = raw_claim.get("evidence_refs")

            if (
                not isinstance(claim_text, str)
                or not claim_text.strip()
                or not isinstance(proposed_refs, list)
            ):
                continue

            valid_refs = []
            claim_citations = []

            for reference in proposed_refs:
                if not isinstance(reference, dict):
                    continue

                source = reference.get("source")
                chunk_index = reference.get("chunk_index")

                if (
                    not isinstance(source, str)
                    or not source.strip()
                    or isinstance(chunk_index, bool)
                    or not isinstance(chunk_index, int)
                ):
                    continue

                citation = evidence_lookup.get(
                    (source, chunk_index)
                )

                if citation is None:
                    continue

                if citation not in claim_citations:
                    claim_citations.append(citation)

                    valid_refs.append({
                        "source": source,
                        "chunk_index": chunk_index,
                    })

            validated_claims.append({
                "text": claim_text.strip(),
                "evidence_refs": valid_refs,
                "citations": claim_citations,
                "citation_status": (
                    "referenced"
                    if valid_refs
                    else "unreferenced"
                ),
            })

            if claim_citations:
                rendered_claims.append(
                    f"{claim_text.strip()} "
                    + " ".join(claim_citations)
                )
            else:
                rendered_claims.append(
                    f"{claim_text.strip()} "
                    "[UNVERIFIED: No valid evidence reference supplied.]"
                )

        if not validated_claims:
            return {
                "answer": (
                    "Research generation produced no valid claims."
                ),
                "evidence": evidence_references,
                "evidence_details": evidence_details,
                "retrieved_chunks": len(retrieved_chunks),
                "claims": [],
                "generation_status": "no_valid_claims",
            }

        answer = "\n\n".join(rendered_claims)

        return {
            "answer": answer,
            "evidence": evidence_references,
            "evidence_details": evidence_details,
            "retrieved_chunks": len(retrieved_chunks),
            "claims": validated_claims,
            "generation_status": "completed",
        }

    def ask(self, question):
        chunks = self.retrieve_research(question)

        return self.generate_answer(
            question,
            chunks,
        )
