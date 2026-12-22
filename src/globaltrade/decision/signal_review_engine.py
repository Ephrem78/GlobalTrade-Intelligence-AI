
class SignalReviewEngine:

    def evaluate(
        self,
        research,
        prediction,
        grounding_evaluation,
        model_readiness,
    ):
        errors = []
        failures = []

        if not isinstance(research, dict):
            raise TypeError("Research must be a dictionary.")

        if not isinstance(prediction, dict):
            raise TypeError("Prediction must be a dictionary.")

        if not isinstance(grounding_evaluation, dict):
            raise TypeError(
                "Grounding evaluation must be a dictionary."
            )

        if not isinstance(model_readiness, dict):
            raise TypeError(
                "Model readiness must be a dictionary."
            )

        if research.get("status") != "success":
            errors.append("Research is unavailable.")

        if prediction.get("status") != "success":
            errors.append("Prediction is unavailable.")

        if grounding_evaluation.get("passed") is not True:
            errors.append(
                "Research grounding has not passed validation."
            )

        readiness_status = model_readiness.get("status")
        readiness_value = model_readiness.get("ready")

        if readiness_status == "insufficient_evidence":
            errors.append(
                "SHORT model readiness evidence is incomplete."
            )

        elif readiness_status == "not_ready":
            failures.append("SHORT model is not ready.")

        elif readiness_status != "ready" or readiness_value is not True:
            errors.append(
                "SHORT model readiness is invalid or inconsistent."
            )

        probability = prediction.get("short_probability")

        if type(probability) not in (int, float):
            errors.append(
                "SHORT probability is missing or invalid."
            )

        elif not 0 <= probability <= 1:
            errors.append(
                "SHORT probability must be between 0 and 1."
            )

        if prediction.get("prediction_target") != (
            "SHORT profitable outcome"
        ):
            errors.append(
                "Prediction target is missing or unexpected."
            )

        if errors:
            decision = "INSUFFICIENT_EVIDENCE"

        elif failures:
            decision = "REJECT"

        else:
            decision = "ACCEPT"

        return {
            "component": "signal_review_engine",
            "decision": decision,
            "eligible_for_paper_trading_evaluation": (
                decision == "ACCEPT"
            ),
            "errors": errors,
            "failures": failures,
            "execution_mode": "read_only",
        }
