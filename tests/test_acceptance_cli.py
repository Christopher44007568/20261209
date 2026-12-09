import io
import unittest
from contextlib import redirect_stdout

from step_scheduler.acceptance import main, run_acceptance


class AcceptanceSuiteTests(unittest.TestCase):
    def test_quick_acceptance_report_passes_all_contract_gates(self):
        report = run_acceptance(quick=True)
        self.assertTrue(report.passed, report.failures)
        self.assertGreaterEqual(report.case_count, 3)
        self.assertLess(report.performance["scheduler_overhead_ratio"], 0.05)
        self.assertLess(report.recovery["recovery_seconds_max"], 0.5)
        self.assertTrue(report.memory["fixed_state_observed"])

    def test_cli_quick_exits_zero_and_prints_human_report(self):
        output = io.StringIO()
        with redirect_stdout(output):
            exit_code = main(["--quick"])
        self.assertEqual(exit_code, 0)
        self.assertIn("status: PASS", output.getvalue())


if __name__ == "__main__":
    unittest.main()
