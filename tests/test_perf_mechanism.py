"""Deterministic check of the throughput mechanism (no wall-clock assertion).

The benchmark script measures wall-clock speedup and gates it at 1.20; this
unit test pins the underlying reason: on the wide-range stress script the
adaptive policy converts substantially more attempted rounds into effective
commits than the immutable fixed scale.
"""

from __future__ import annotations

import unittest

from scale_control.controller import ControllerConfig
from scale_control.scenario import ScriptedGradientSource, build_schedule, make_direction
from scale_control.trainer import DistributedStressRunner


class TestThroughputMechanism(unittest.TestCase):
    def test_adaptive_yields_more_effective_steps(self):
        rounds = 120
        dimension = 2048
        schedule = build_schedule(length=rounds, seed=20261209,
                                  normal_range=(0.5, 2.0))
        direction = make_direction(dimension, seed=101)
        source = ScriptedGradientSource(schedule, dimension, direction)

        fixed = DistributedStressRunner(
            schedule, dimension, world_size=8, policy="fixed",
            lr=0.01, momentum=0.0, kernel_mode="exact",
            controller_config=ControllerConfig(init_exp=16),
            record_snapshots=False, gradient_source=source,
        ).run()
        adaptive = DistributedStressRunner(
            schedule, dimension, world_size=8, policy="adaptive",
            lr=0.01, momentum=0.0, kernel_mode="exact",
            controller_config=ControllerConfig(init_exp=16),
            record_snapshots=False, gradient_source=source,
        ).run()

        self.assertGreater(adaptive.metrics["commits"], fixed.metrics["commits"])
        yield_ratio = adaptive.metrics["commits"] / max(1, fixed.metrics["commits"])
        self.assertGreaterEqual(yield_ratio, 1.2,
                                msg=f"commit yield ratio={yield_ratio:.3f}")
        self.assertLessEqual(adaptive.metrics["overflow_skips"],
                             fixed.metrics["overflow_skips"])
        self.assertEqual(adaptive.metrics["lockstep_violations"], 0)


if __name__ == "__main__":
    unittest.main()
