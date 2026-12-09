"""The <=5% resource-overhead gate and O(1) controller state."""

from __future__ import annotations

import unittest

from scale_control.controller import AdaptiveScaleController, ControllerConfig
from scale_control.resource import module_overhead_report


class TestResourceOverhead(unittest.TestCase):
    def test_overhead_within_5_percent_at_realistic_dimensions(self):
        for dimension in (16384, 65536, 1_048_576):
            report = module_overhead_report(dimension=dimension)
            self.assertTrue(
                report["passed"],
                msg=(f"D={dimension} fp64={report['overhead_ratio_vs_fp64_params']:.3e} "
                     f"fp32={report['overhead_ratio_vs_fp32_params']:.3e}"),
            )
            self.assertLessEqual(report["overhead_ratio_vs_fp32_params"], 0.05)

    def test_lean_numeric_footprint_is_tiny(self):
        report = module_overhead_report(dimension=8192)
        # A few scalar state slots + one control record: well under 1% of
        # FP32 parameter bytes even at the benchmark tensor size.
        self.assertLess(report["overhead_ratio_numeric_vs_fp32"], 0.02)
        self.assertLess(report["numeric_control_bytes"], 2048)

    def test_controller_state_is_constant_size(self):
        controller = AdaptiveScaleController(ControllerConfig())
        for gmax in [0.0, 1e-7, 1.0, 1e4] * 50:
            controller.observe(gmax)
        report = module_overhead_report(dimension=1 << 20, controller=controller)
        self.assertTrue(report["controller_state_is_o_d"])
        # Counters grow but the serialized state stays a small fixed graph.
        self.assertLess(report["controller_state_bytes"], 4096)


if __name__ == "__main__":
    unittest.main()
