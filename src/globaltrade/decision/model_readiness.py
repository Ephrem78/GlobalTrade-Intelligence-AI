
from typing import Any


class ModelReadinessGate:
    REQUIRED_CHECKS = (
        "evaluation_reproduced",
        "model_and_features_saved",
        "preprocessing_consistent",
        "unseen_live_data_tested",
        "execution_costs_accounted",
        "prediction_quality_monitored",
        "failure_conditions_defined",
    )

    def evaluate(self, checks: dict[str, Any]) -> dict:
        if not isinstance(checks, dict):
            raise TypeError("Checks must be a dictionary.")

        missing = [
            name
            for name in self.REQUIRED_CHECKS
            if name not in checks
        ]

        invalid = [
            name
            for name in self.REQUIRED_CHECKS
            if name in checks and type(checks[name]) is not bool
        ]

        failed = [
            name
            for name in self.REQUIRED_CHECKS
            if checks.get(name) is False
        ]

        if missing or invalid:
            status = "insufficient_evidence"
            ready = False
        elif failed:
            status = "not_ready"
            ready = False
        else:
            status = "ready"
            ready = True

        return {
            "component": "model_readiness_gate",
            "status": status,
            "ready": ready,
            "required_checks": len(self.REQUIRED_CHECKS),
            "passed_checks": sum(
                checks.get(name) is True
                for name in self.REQUIRED_CHECKS
            ),
            "missing_checks": missing,
            "invalid_checks": invalid,
            "failed_checks": failed,
        }
