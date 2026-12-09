"""The 1e-6 final-parameter equivalence versus the high-precision path."""

from __future__ import annotations

import unittest

from scale_control.equivalence import (
    EQUIVALENCE_TOLERANCE,
    EXACT_MODE_TOLERANCE,
    equivalence_report,
    max_relative_parameter_gap,
    run_equivalence,
)


class TestEquivalence(unittest.TestCase):
    def test_exact_scale_path_is_bit_stable(self):
        result = run_equivalence(rounds=1024, dimension=16, mode="exact",
                                 compensate=False, tolerance=EXACT_MODE_TOLERANCE)
        self.assertTrue(result.passed)
        self.assertEqual(result.relative_gap, 0.0)
        self.assertEqual(result.overflow_skips, 0)

    def test_fp16_with_error_feedback_within_1e6(self):
        result = run_equivalence(rounds=2048, dimension=16, mode="fp16",
                                 compensate=True, tolerance=EQUIVALENCE_TOLERANCE)
        self.assertLessEqual(result.relative_gap, EQUIVALENCE_TOLERANCE,
                             msg=f"gap={result.relative_gap:.3e}")
        # Comfortable margin for cross-platform struct rounding.
        self.assertLess(result.relative_gap, 5e-7)
        self.assertGreater(result.commits, 2000)

    def test_equivalence_report_gates(self):
        report = equivalence_report()
        self.assertTrue(report["all_gates_passed"])
        self.assertLessEqual(report["fp16_error_feedback"]["relative_gap"], 1e-6)
        self.assertEqual(report["exact_scale"]["relative_gap"], 0.0)

    def test_gap_helper(self):
        rel, abs_gap = max_relative_parameter_gap([1.0, 2.0], [1.0 + 1e-7, 2.0])
        self.assertAlmostEqual(rel, 1e-7, places=12)
        self.assertAlmostEqual(abs_gap, 1e-7, places=12)
        with self.assertRaises(ValueError):
            max_relative_parameter_gap([1.0], [1.0, 2.0])


if __name__ == "__main__":
    unittest.main()
