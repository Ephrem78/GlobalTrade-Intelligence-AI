
class SignalReviewService:

    def __init__(
        self,
        market_research_agent,
        model_readiness_gate,
        signal_review_engine,
    ):
        self.market_research_agent = market_research_agent
        self.model_readiness_gate = model_readiness_gate
        self.signal_review_engine = signal_review_engine

    def review(self, question, model_checks):
        market_run = self.market_research_agent.run(question)

        readiness = self.model_readiness_gate.evaluate(
            model_checks
        )

        report = market_run["report"]

        decision = self.signal_review_engine.evaluate(
            research=report["research"],
            prediction=report["prediction"],
            grounding_evaluation=market_run[
                "grounding_evaluation"
            ],
            model_readiness=readiness,
        )

        return {
            "run_id": market_run["run_id"],
            "service": "signal_review_service",
            "execution_mode": "read_only",
            "model_readiness": readiness,
            "signal_review": decision,
            "market_research": market_run,
        }
