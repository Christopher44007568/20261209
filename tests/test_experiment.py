import unittest

from gradient_accumulation.experiment import (
    BenchmarkConfig,
    ExperimentReport,
    run_experiment,
)


class ExperimentTests(unittest.TestCase):
    def test_small_acceptance_run_passes_both_gates(self):
        config = BenchmarkConfig(
            batch_size=64,
            hidden_dim=8,
            steps=4,
            repetitions=2,
            warmup=0,
        )
        report = run_experiment(config)
        self.assertLessEqual(
            report.parameter_max_abs_error, config.max_param_deviation
        )
        self.assertGreaterEqual(report.throughput_ratio, config.min_throughput_ratio)
        self.assertTrue(report.passed)

    def test_fast_run_cannot_excuse_parameter_drift(self):
        config = BenchmarkConfig()
        report = ExperimentReport(
            config=config,
            parameter_max_abs_error=1e-3,
            full_batch_throughput=1000.0,
            accumulated_throughput=5000.0,
            throughput_ratio=5.0,
            full_batch_loss=1.0,
            accumulated_loss=1.0,
        )
        self.assertTrue(report.throughput_ok)
        self.assertFalse(report.correctness_ok)
        self.assertFalse(report.passed)

    def test_slow_but_exact_run_fails_throughput_gate(self):
        config = BenchmarkConfig()
        report = ExperimentReport(
            config=config,
            parameter_max_abs_error=0.0,
            full_batch_throughput=1000.0,
            accumulated_throughput=500.0,
            throughput_ratio=0.5,
            full_batch_loss=1.0,
            accumulated_loss=1.0,
        )
        self.assertTrue(report.correctness_ok)
        self.assertFalse(report.throughput_ok)
        self.assertFalse(report.passed)

    def test_acceptance_boundaries_are_inclusive(self):
        config = BenchmarkConfig()
        report = ExperimentReport(
            config=config,
            parameter_max_abs_error=config.max_param_deviation,
            full_batch_throughput=1000.0,
            accumulated_throughput=800.0,
            throughput_ratio=config.min_throughput_ratio,
            full_batch_loss=1.0,
            accumulated_loss=1.0,
        )
        self.assertTrue(report.correctness_ok)
        self.assertTrue(report.throughput_ok)
        self.assertTrue(report.passed)


if __name__ == "__main__":
    unittest.main()
