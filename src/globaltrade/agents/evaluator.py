
import re


class AgentEvaluator:
    """
    Evaluates the structural correctness of agent reports.

    Checks data integrity and citation traceability.
    It does not determine whether research claims are true.
    """

    def evaluate(self, report):
        checks = {}

        research = report.get("research", {})
        prediction = report.get("prediction", {})

        # Check that successful research has an answer.
        if research.get("status") == "success":
            checks["research_answer_present"] = bool(
                research.get("findings")
            )
        else:
            checks["research_answer_present"] = True


        # Check evidence and retrieved chunk consistency.
        evidence = research.get("evidence", [])
        evidence_details = research.get(
            "evidence_details",
            [],
        )
        retrieved_chunks = research.get(
            "retrieved_chunks",
            0,
        )

        checks["evidence_count_consistent"] = (
            isinstance(evidence, list)
            and isinstance(retrieved_chunks, int)
            and not isinstance(retrieved_chunks, bool)
            and retrieved_chunks >= 0
            and len(evidence) == retrieved_chunks
        )

        # Check that actual evidence passages are preserved.
        checks["evidence_details_valid"] = (
            isinstance(evidence_details, list)
            and len(evidence_details) == retrieved_chunks
            and all(
                isinstance(item, dict)
                and isinstance(item.get("source"), str)
                and bool(item.get("source").strip())
                and isinstance(item.get("chunk_index"), int)
                and not isinstance(item.get("chunk_index"), bool)
                and item.get("chunk_index") >= 0
                and isinstance(item.get("text"), str)
                and bool(item.get("text").strip())
                for item in evidence_details
            )
        )


        # Extract citations from the research answer.
        findings = research.get("findings") or ""

        citations = re.findall(
            r"\[source: [^\]]+\]",
            findings,
        )

        # Research with evidence must contain citations.
        if (
            research.get("status") == "success"
            and retrieved_chunks > 0
        ):
            checks["research_citations_present"] = bool(
                citations
            )
        else:
            checks["research_citations_present"] = True

        # Every citation must match a retrieved evidence reference.
        checks["research_citations_valid"] = all(
            citation in evidence
            for citation in citations
        )

        # Check prediction probability.
        if prediction.get("status") == "success":
            probability = prediction.get(
                "short_probability"
            )

            checks["prediction_probability_valid"] = (
                isinstance(probability, (int, float))
                and not isinstance(probability, bool)
                and 0 <= probability <= 1
            )
        else:
            checks["prediction_probability_valid"] = True

        # Check prediction target.
        checks["prediction_target_consistent"] = (
            prediction.get("status") != "success"
            or prediction.get("prediction_target")
            == "SHORT profitable outcome"
        )

        # Check tool statuses.
        valid_statuses = {
            "success",
            "failed",
            "not_requested",
        }

        checks["tool_status_valid"] = (
            research.get("status") in valid_statuses
            and prediction.get("status") in valid_statuses
        )

        passed = all(checks.values())

        return {
            "passed": passed,
            "checks": checks,
            "failed_checks": [
                name
                for name, result in checks.items()
                if not result
            ],
        }
