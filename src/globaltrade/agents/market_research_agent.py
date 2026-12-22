
import time
import uuid
from datetime import datetime, timezone
from globaltrade.agents.evaluator import AgentEvaluator
from globaltrade.agents.grounding_evaluator import GroundingEvaluator

class MarketResearchAgent:
    """
    Coordinates existing research and prediction services.

    The agent is read-only.
    It cannot execute trades or modify market data.
    """

    AVAILABLE_TOOLS = {
        "research",
        "prediction",
    }

    def __init__(
        self,
        research_service,
        prediction_function,
        allowed_tools=None,
        grounding_evaluator=None,
    ):
        self.research_service = research_service
        self.prediction_function = prediction_function

        self.allowed_tools = (
            set(allowed_tools)
            if allowed_tools is not None
            else self.AVAILABLE_TOOLS.copy()
        )

        unknown_tools = self.allowed_tools - self.AVAILABLE_TOOLS

        if unknown_tools:
            raise ValueError(
                f"Unknown tools: {sorted(unknown_tools)}"
            )

        # Process-local audit records for this first version.
        self.audit_log = []
        self.evaluator = AgentEvaluator()
        self.grounding_evaluator = grounding_evaluator

    def execute_tool(self, run_id, tool_name, question):
        """
        Execute one permitted tool and record its outcome.
        """

        if tool_name not in self.allowed_tools:
            raise PermissionError(
                f"Agent is not permitted to use: {tool_name}"
            )

        start_time = time.monotonic()

        record = {
            "run_id": run_id,
            "tool": tool_name,
            "timestamp": datetime.now(
                timezone.utc
            ).isoformat(),
        }

        try:
            if tool_name == "research":
                result = self.research_service.ask(question)

            elif tool_name == "prediction":
                result = self.prediction_function()

            record["status"] = "success"

            return {
                "status": "success",
                "result": result,
            }

        except Exception as error:
            record["status"] = "failed"
            record["error_type"] = type(error).__name__

            return {
                "status": "failed",
                "error": (
                    f"{tool_name.capitalize()} tool "
                    "is temporarily unavailable."
                ),
            }

        finally:
            record["duration_ms"] = round(
                (time.monotonic() - start_time) * 1000,
                2,
            )

            self.audit_log.append(record)

    def build_report(self, results):
        """
        Combine research and prediction results
        into one structured market intelligence report.
        """

        research_output = results.get("research", {})
        prediction_output = results.get("prediction", {})

        research_data = (
            research_output.get("result", {})
            if research_output.get("status") == "success"
            else {}
        )

        prediction_data = (
            prediction_output.get("result", {})
            if prediction_output.get("status") == "success"
            else {}
        )

        return {
            "market": prediction_data.get(
                "instrument",
                "not_available",
            ),

            "research": {
                "status": research_output.get(
                    "status",
                    "not_requested",
                ),
                "findings": research_data.get("answer"),
                "claims": research_data.get("claims", []),
                "evidence": research_data.get("evidence", []),
                "evidence_details": research_data.get(
                    "evidence_details",
                    [],
                ),
                "retrieved_chunks": research_data.get(
                    "retrieved_chunks",
                    0,
                ),
            },

            "prediction": {
                "status": prediction_output.get(
                    "status",
                    "not_requested",
                ),
                "model": prediction_data.get("model"),
                "prediction_target": prediction_data.get(
                    "prediction_target"
                ),
                "short_probability": prediction_data.get(
                    "short_probability"
                ),
                "short_probability_percent": prediction_data.get(
                    "short_probability_percent"
                ),
                "signal_time": prediction_data.get("signal_time"),
                "data_source": prediction_data.get("data_source"),
            },

            "limitations": [
                "Model predictions are uncertain.",
                "Historical predictions do not guarantee future results.",
                "This report does not execute trades.",
            ],
        }

    def run(
        self,
        question,
        requested_tools=None,
    ):
        """
        Run the agent using explicitly requested tools.

        No autonomous tool selection or trading execution.
        """

        if not isinstance(question, str) or len(question.strip()) < 3:
            raise ValueError(
                "Question must contain at least three characters."
            )

        tools = (
            list(requested_tools)
            if requested_tools is not None
            else ["research", "prediction"]
        )

        # Reject duplicate tool requests.
        if len(tools) != len(set(tools)):
            raise ValueError(
                "Duplicate tool requests are not allowed."
            )

        # Reject tools that do not exist.
        unknown_tools = set(tools) - self.AVAILABLE_TOOLS

        if unknown_tools:
            raise ValueError(
                f"Unknown tools: {sorted(unknown_tools)}"
            )

        # Reject tools the agent is not authorized to use.
        unauthorized_tools = set(tools) - self.allowed_tools

        if unauthorized_tools:
            raise PermissionError(
                "Agent is not permitted to use: "
                f"{sorted(unauthorized_tools)}"
            )

        # Start execution only after validation succeeds.
        run_id = str(uuid.uuid4())

        results = {}

        for tool_name in tools:
            results[tool_name] = self.execute_tool(
                run_id,
                tool_name,
                question,
            )

        report = self.build_report(results)

        evaluation = self.evaluator.evaluate(report)

        grounding_evaluation = {
            "status": "not_configured",
            "passed": None,
            "claims": [],
        }

        if self.grounding_evaluator is not None:
            grounding_evaluation = (
                self.grounding_evaluator.evaluate(
                    report["research"]
                )
            )

        return {
            "run_id": run_id,
            "agent": "market_research_agent",
            "question": question,
            "results": results,
            "audit_records": [
                record.copy()
                for record in self.audit_log
                if record["run_id"] == run_id
            ],
            "execution_mode": "read_only",
            "report": report,
            "evaluation": evaluation,
            "grounding_evaluation": grounding_evaluation,
        }