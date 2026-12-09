import unittest

from actrecompute.benchmark import evaluate_report, run_comparison
from actrecompute.config import ModelConfig


class PerformanceContractTests(unittest.TestCase):
    def test_gate_evaluation_logic(self):
        passing = {
            "aggregate": {
                "uniform": {
                    "memory_reduction_total_min": 0.35,
                    "wall_time_ratio_median": 1.25,
                    "losses_exact": True,
                    "parameter_digest_match": True,
                }
            }
        }
        checks = evaluate_report(passing)
        self.assertTrue(checks["passed"])

        failing_memory = {
            "aggregate": {
                "uniform": {
                    "memory_reduction_total_min": 0.10,
                    "wall_time_ratio_median": 1.25,
                    "losses_exact": True,
                    "parameter_digest_match": True,
                }
            }
        }
        self.assertFalse(evaluate_report(failing_memory)["passed"])

        failing_time = {
            "aggregate": {
                "selective": {
                    "memory_reduction_total_min": 0.40,
                    "wall_time_ratio_median": 1.50,
                    "losses_exact": True,
                    "parameter_digest_match": True,
                }
            }
        }
        self.assertFalse(evaluate_report(failing_time)["passed"])

    def test_small_benchmark_preserves_exactness_and_activation_savings(self):
        report = run_comparison(
            ModelConfig(batch_size=16, width=8, layers=12, seed=909),
            warmup=0,
            steps=1,
            repeats=1,
            window=3,
            save_budget=2,
        )
        self.assertTrue(report["checks"]["numerical_equivalence_met"])
        for name in ("uniform", "selective"):
            comparison = report["rounds"][0]["comparisons"][name]
            self.assertGreaterEqual(
                comparison["memory_reduction_dynamic"], 0.30
            )
            self.assertTrue(comparison["losses_exact"])
            self.assertTrue(comparison["parameter_digest_match"])


if __name__ == "__main__":
    unittest.main()
