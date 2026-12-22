import re
import json

class OllamaGroundingJudge:
    """
    Uses a local Ollama model to compare research claims
    against retrieved evidence.
    """

    def __init__(
        self,
        post_json,
        ollama_url,
        model,
    ):
        self.post_json = post_json
        self.ollama_url = ollama_url
        self.model = model

    def __call__(self, answer, evidence_details, structured_claims=None,):
        evidence = []

        for item in evidence_details:
            reference = (
                f"[source: {item['source']}, "
                f"chunk: {item['chunk_index']}]"
            )

            evidence.append({
                "reference": reference,
                "text": item["text"],
            })

        prompt = {
            "answer": answer,
            "evidence": evidence,
            "structured_claims": structured_claims,
        }

        result = self.post_json(
            f"{self.ollama_url}/api/chat",
            {
                "model": self.model,
                "stream": False,
                "format": "json",
                "options": {
                    "temperature": 0.0,
                },
                "messages": [
                    {
                        "role": "system",
                                                "content": (
                            "Evaluate factual claims using only "
                            "the supplied evidence.\n"
                            "If structured_claims are supplied, "
                            "evaluate those exact claims in their "
                            "original order. Do not invent or omit "
                            "claims.\n"
                            "For each structured claim, use only "
                            "its own candidate citations. Never "
                            "borrow a citation from another claim.\n"
                            "If a claim has no candidate citations, "
                            "return null for its citation and use "
                            "insufficient as its verdict.\n"
                            "If structured_claims are not supplied, "
                            "extract each factual claim from the "
                            "answer separately.\n"
                            "A claim is supported only when its "
                            "cited evidence directly supports it.\n"
                            "A claim is contradicted when its "
                            "cited evidence conflicts with it.\n"
                            "Use insufficient when evidence does "
                            "not establish the claim.\n"
                            "Do not use outside knowledge.\n"
                            "Return JSON with this structure:\n"
                            "{"
                            '"claims": ['
                            "{"
                            '"claim": "claim text",'
                            '"citation": "exact reference or null",'
                            '"verdict": "supported, contradicted, '
                            'or insufficient",'
                            '"reason": "brief explanation"'
                            "}"
                            "]}"
                        ),
                    },
                    {
                        "role": "user",
                        "content": json.dumps(prompt),
                    },
                ],
            },
        )

        content = result["message"]["content"]

        return json.loads(content)


class GroundingEvaluator:
    """
    Validates semantic grounding judgments.

    The judge is injected so tests do not need Ollama.
    """

    VALID_VERDICTS = {
        "supported",
        "contradicted",
        "insufficient",
    }

    def __init__(self, judge_function):
        self.judge_function = judge_function

    def evaluate(self, research):
        if research.get("status") != "success":
            return {
                "status": "not_applicable",
                "passed": None,
                "claims": [],
            }

        evidence_details = research.get(
            "evidence_details",
            [],
        )

        answer = research.get("findings") or ""

        if not evidence_details or not answer:
            return {
                "status": "insufficient_input",
                "passed": False,
                "claims": [],
            }

        try:
            structured_claims = research.get("claims")

            if (
                isinstance(structured_claims, list)
                and structured_claims
            ):
                judgment = self.judge_function(
                    answer,
                    evidence_details,
                    structured_claims,
                )
            else:
                judgment = self.judge_function(
                    answer,
                    evidence_details,
                )

            claims = judgment["claims"]

            if not isinstance(claims, list) or not claims:
                raise ValueError(
                    "The judge returned no claims."
                )

            valid_references = {
                (
                    f"[source: {item['source']}, "
                    f"chunk: {item['chunk_index']}]"
                )
                for item in evidence_details
            }

            answer_citations = re.findall(
                r"\[source: [^\]]+\]",
                answer,
            )

            recoverable_citation = None

            if (
                len(answer_citations) == 1
                and answer_citations[0] in valid_references
            ):
                recoverable_citation = answer_citations[0]

            validated_claims = []

            validated_claims = []

            for claim_index, item in enumerate(claims):
                claim_specific_references = None

                if (
                    isinstance(structured_claims, list)
                    and structured_claims
                ):
                    if claim_index >= len(structured_claims):
                        raise ValueError(
                            "The judge returned more claims "
                            "than the research service supplied."
                        )

                    source_claim = structured_claims[claim_index]

                    if not isinstance(source_claim, dict):
                        raise ValueError(
                            "Invalid structured research claim."
                        )

                    claim_text = source_claim.get("text")

                    if (
                        not isinstance(claim_text, str)
                        or not claim_text.strip()
                    ):
                        raise ValueError(
                            "Invalid structured research claim text."
                        )

                    claim_specific_references = set(
                        source_claim.get("citations", [])
                    )
                if not isinstance(item, dict):
                    raise ValueError(
                        "Invalid claim structure."
                    )

                claim = item.get("claim")
                citation = item.get("citation")
                verdict = item.get("verdict")
                reason = item.get("reason")

                if (
                    not isinstance(claim, str)
                    or not claim.strip()
                    or verdict not in self.VALID_VERDICTS
                    or not isinstance(reason, str)
                ):
                    raise ValueError(
                        "Invalid claim judgment."
                    )

                if (
                    not isinstance(citation, str)
                    or citation in ("null", "None", "")
                ):
                    citation = None

                if citation is not None:
                    if (
                        citation not in valid_references
                        or citation not in answer_citations
                    ):
                        citation = None

                    if (
                        citation is not None
                        and claim_specific_references is not None
                        and citation not in claim_specific_references
                    ):
                        citation = None
                if citation is None:
                    verdict = "insufficient"

                validated_claims.append({
                    "claim": (
                        claim_text
                        if claim_specific_references is not None
                        else claim
                    ),
                    "citation": citation,
                    "verdict": verdict,
                    "reason": reason,
                })

            passed = all(
                item["verdict"] == "supported"
                for item in validated_claims
            )

            return {
                "status": "completed",
                "passed": passed,
                "claims": validated_claims,
            }

        except Exception as error:
            return {
                "status": "error",
                "passed": None,
                "claims": [],
                "error_type": type(error).__name__,
                "error": str(error),
            }