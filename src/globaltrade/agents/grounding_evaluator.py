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

    def __call__(self, answer, evidence_details):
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
                            "Evaluate factual claims in the answer "
                            "using only the supplied evidence.\n"
                            "Extract each factual claim separately.\n"
                            "For each claim, identify its exact "
                            "citation reference from the answer.\n"
                            "If there is no citation, use null.\n"
                            "A claim is supported only when its "
                            "cited evidence directly supports it.\n"
                            "A claim is contradicted when its "
                            "cited evidence conflicts with it.\n"
                            "Use insufficient when the evidence "
                            "does not establish the claim.\n"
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

            for item in claims:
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

                # Recover only when the model incorrectly returns
                # JSON null as the string "null".
                if citation == "null":
                    citation = recoverable_citation

                elif citation in ("None", ""):
                    citation = None

                if citation is not None:
                    if (
                        not isinstance(citation, str)
                        or citation not in valid_references
                    ):
                        raise ValueError(
                            "The judge returned an "
                            "unknown evidence reference."
                        )

                    if citation not in answer_citations:
                        raise ValueError(
                            "The judge returned a citation "
                            "that does not appear in the answer."
                        )

                if citation is None:
                    verdict = "insufficient"

                validated_claims.append({
                    "claim": claim,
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
            }