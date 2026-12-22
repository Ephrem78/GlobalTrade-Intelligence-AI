
import unittest

from globaltrade.decision.model_readiness import ModelReadinessGate


class TestModelReadinessGate(unittest.TestCase):

    def setUp(self):
        self.gate = ModelReadinessGate()

        self.valid_checks = {
            name: True
            for name in self.gate.REQUIRED_CHECKS
        }

    def test_all_checks_pass(self):
        result = self.gate.evaluate(self.valid_checks)

        self.assertEqual(result["status"], "ready")
        self.assertTrue(result["ready"])
        self.assertEqual(result["passed_checks"], 7)

    def test_failed_check_blocks_readiness(self):
        checks = self.valid_checks.copy()
        checks["execution_costs_accounted"] = False

        result = self.gate.evaluate(checks)

        self.assertEqual(result["status"], "not_ready")
        self.assertFalse(result["ready"])
        self.assertEqual(
            result["failed_checks"],
            ["execution_costs_accounted"],
        )

    def test_missing_check_returns_insufficient_evidence(self):
        checks = self.valid_checks.copy()
        del checks["model_and_features_saved"]

        result = self.gate.evaluate(checks)

        self.assertEqual(
            result["status"],
            "insufficient_evidence",
        )
        self.assertFalse(result["ready"])

    def test_invalid_check_type_returns_insufficient_evidence(self):
        checks = self.valid_checks.copy()
        checks["evaluation_reproduced"] = "true"

        result = self.gate.evaluate(checks)

        self.assertEqual(
            result["status"],
            "insufficient_evidence",
        )
        self.assertIn(
            "evaluation_reproduced",
            result["invalid_checks"],
        )

    def test_non_dictionary_input_is_rejected(self):
        with self.assertRaises(TypeError):
            self.gate.evaluate(None)


if __name__ == "__main__":
    unittest.main()
