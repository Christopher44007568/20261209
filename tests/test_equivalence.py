import unittest

from step_scheduler import (
    AccumulationRule,
    InlineWorkerPool,
    ProcessWorkerPool,
    ScheduleConfig,
    run_windowed_training,
)
from step_scheduler.acceptance import run_equivalence_case
from step_scheduler.workload import dynamic_sizes, make_specs_from_sizes


CONFIG = ScheduleConfig(
    initial_lr=0.03,
    lr_milestones=(2, 5, 8),
    lr_decay_factor=0.1,
    initial_weight_decay=0.01,
    wd_milestones=(3, 7),
    wd_decay_factor=0.5,
)


class TopologyEquivalenceTests(unittest.TestCase):
    def test_worker_counts_and_accumulation_boundaries_match_reference(self):
        scenarios = [
            (
                "dynamic-microbatches",
                dynamic_sizes(20, seed=12, min_size=1, max_size=7),
                AccumulationRule.microbatches(3),
            ),
            (
                "sample-quota",
                dynamic_sizes(24, seed=13, min_size=2, max_size=9),
                AccumulationRule.samples(18),
            ),
            (
                "uneven-tail",
                (1, 13, 2, 11, 3, 9, 4, 7, 5, 6, 1, 2),
                AccumulationRule.microbatches(4),
            ),
        ]
        for name, sizes, rule in scenarios:
            with self.subTest(name=name):
                result = run_equivalence_case(
                    name, sizes, rule, CONFIG, dim=6, seed=800 + len(name)
                )
                self.assertTrue(result.passed, result.failures)
                self.assertEqual(
                    set(result.update_counts),
                    {"reference-w1", "workers-w2", "workers-w4", "workers-w8"},
                )
                for count in result.update_counts.values():
                    self.assertEqual(count, result.expected_updates)
                self.assertLess(result.max_relative_error, 1e-6)
                self.assertTrue(result.exact_match)
                self.assertTrue(result.decay_count_matches)

    def test_os_process_workers_are_bitwise_equivalent(self):
        sizes = dynamic_sizes(12, seed=91, min_size=1, max_size=5)
        specs = make_specs_from_sizes(sizes, dim=5, seed=91)
        initial = [0.03 * ((index % 7) - 3) for index in range(6)]
        rule = AccumulationRule.microbatches(3)

        reference = run_windowed_training(
            specs, CONFIG, rule, initial, InlineWorkerPool(1)
        )
        reference_schedule_events = [
            event for event in reference.events if type(event).__name__ == "ScheduleEvent"
        ]

        for worker_count in (2, 4, 8):
            with self.subTest(worker_count=worker_count):
                with ProcessWorkerPool(worker_count) as pool:
                    distributed = run_windowed_training(
                        specs, CONFIG, rule, initial, pool
                    )

                self.assertEqual(
                    distributed.scheduler.completed_updates,
                    reference.scheduler.completed_updates,
                )
                self.assertEqual(
                    distributed.final_parameters, reference.final_parameters
                )
                self.assertEqual(
                    [
                        event
                        for event in distributed.events
                        if type(event).__name__ == "ScheduleEvent"
                    ],
                    reference_schedule_events,
                )


if __name__ == "__main__":
    unittest.main()
