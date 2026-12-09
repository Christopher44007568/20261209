import unittest

from step_scheduler import (
    AccumulationRule,
    CancellationToken,
    ListEventSink,
    MicroBatchResult,
    SGDWeightDecay,
    ScheduleConfig,
    StepScheduler,
    TrainingCancelled,
)


def make_scheduler(rule=None, config=None, parameters=None, sink=None, token=None):
    params = list(parameters if parameters is not None else [0.0, 0.0])
    optimizer = SGDWeightDecay(params)
    scheduler = StepScheduler(
        config or ScheduleConfig(initial_lr=0.1, initial_weight_decay=0.0),
        rule or AccumulationRule.microbatches(2),
        optimizer,
        event_sink=sink,
        cancel_token=token,
    )
    return scheduler, optimizer


class ScheduleTests(unittest.TestCase):
    def test_milestone_triggers_use_one_based_update_numbers(self):
        config = ScheduleConfig(
            initial_lr=0.1,
            lr_milestones=(2, 4),
            lr_decay_factor=0.1,
            initial_weight_decay=0.02,
            wd_milestones=(3,),
            wd_decay_factor=0.5,
        )
        sink = ListEventSink()
        scheduler, optimizer = make_scheduler(
            rule=AccumulationRule.microbatches(1), config=config, sink=sink
        )
        gradient = [1.0, 1.0]
        for update_number in range(1, 5):
            scheduler.record(MicroBatchResult(update_number, 1, gradient))

        lr_events = sink.schedule_events("lr_decay")
        wd_events = sink.schedule_events("wd_decay")
        self.assertEqual([event.update_number for event in lr_events], [2, 4])
        self.assertEqual([event.milestone for event in lr_events], [2, 4])
        self.assertEqual([event.update_number for event in wd_events], [3])
        self.assertAlmostEqual(lr_events[0].new_value, 0.01)
        self.assertAlmostEqual(lr_events[1].new_value, 0.001)
        self.assertAlmostEqual(wd_events[0].new_value, 0.01)
        self.assertEqual(scheduler.completed_updates, 4)

    def test_invalid_milestones_and_limits(self):
        with self.assertRaises(ValueError):
            ScheduleConfig(lr_milestones=(0, 2))
        with self.assertRaises(ValueError):
            ScheduleConfig(lr_milestones=(2, 2))
        with self.assertRaises(ValueError):
            AccumulationRule.microbatches(0)
        with self.assertRaises(ValueError):
            AccumulationRule("unknown", 1)


class BoundaryTests(unittest.TestCase):
    def test_microbatch_boundary_performs_one_update_and_resets(self):
        sink = ListEventSink()
        scheduler, optimizer = make_scheduler(
            rule=AccumulationRule.microbatches(2),
            config=ScheduleConfig(initial_lr=0.1, initial_weight_decay=0.0),
            parameters=[1.0, 2.0],
            sink=sink,
        )
        first = scheduler.record(MicroBatchResult(0, 2, [1.0, 0.0]))
        self.assertFalse(first.stepped)
        self.assertEqual(scheduler.pending_microbatches, 1)

        second = scheduler.record(MicroBatchResult(1, 2, [0.0, 1.0]))
        self.assertTrue(second.stepped)
        self.assertEqual(second.update_number, 1)
        self.assertEqual(second.samples, 4)
        self.assertEqual(scheduler.completed_updates, 1)
        self.assertEqual(scheduler.pending_microbatches, 0)
        self.assertEqual(scheduler.pending_samples, 0)

        # Summed gradients [1, 1] are normalized by four samples -> [0.25, 0.25].
        self.assertAlmostEqual(optimizer.parameters[0], 0.975)
        self.assertAlmostEqual(optimizer.parameters[1], 1.975)
        self.assertEqual(len(sink.step_events()), 1)

    def test_tail_window_is_flushed_instead_of_skipped(self):
        scheduler, _ = make_scheduler(rule=AccumulationRule.microbatches(4))
        for sequence_id in range(6):
            scheduler.record(
                MicroBatchResult(sequence_id, 1, [float(sequence_id), 0.0])
            )
        self.assertEqual(scheduler.completed_updates, 1)
        tail = scheduler.finish()
        self.assertIsNotNone(tail)
        self.assertTrue(tail.tail)
        self.assertEqual(tail.update_number, 2)
        self.assertEqual(scheduler.completed_updates, 2)
        self.assertIsNone(scheduler.finish())
        self.assertEqual(scheduler.completed_updates, 2)

    def test_sample_rule_closes_at_microbatch_boundary_with_overshoot(self):
        scheduler, _ = make_scheduler(rule=AccumulationRule.samples(5))
        outcome = scheduler.record(MicroBatchResult(0, 3, [1.0, 0.0]))
        self.assertFalse(outcome.stepped)
        outcome = scheduler.record(MicroBatchResult(1, 4, [1.0, 0.0]))
        self.assertTrue(outcome.stepped)
        self.assertEqual(outcome.samples, 7)
        self.assertEqual(scheduler.completed_updates, 1)

    def test_zero_sample_window_is_deterministic_noop(self):
        scheduler, optimizer = make_scheduler(
            rule=AccumulationRule.microbatches(2), parameters=[1.0, 1.0]
        )
        scheduler.record(MicroBatchResult(0, 0, [0.0, 0.0]))
        outcome = scheduler.record(MicroBatchResult(1, 0, [0.0, 0.0]))
        self.assertFalse(outcome.stepped)
        self.assertTrue(outcome.empty_window)
        self.assertEqual(scheduler.completed_updates, 0)
        self.assertEqual(optimizer.parameters, [1.0, 1.0])

    def test_gradient_length_mismatch_is_rejected(self):
        scheduler, _ = make_scheduler(parameters=[1.0])
        with self.assertRaises(ValueError):
            scheduler.record(MicroBatchResult(0, 1, [1.0, 2.0]))


class CancellationTests(unittest.TestCase):
    def test_cancellation_blocks_next_microbatch_without_extra_step(self):
        token = CancellationToken()
        scheduler, _ = make_scheduler(
            rule=AccumulationRule.microbatches(2), token=token
        )
        scheduler.record(MicroBatchResult(0, 1, [1.0, 0.0]))
        scheduler.cancel("stop now")
        with self.assertRaises(TrainingCancelled):
            scheduler.record(MicroBatchResult(1, 1, [1.0, 0.0]))
        self.assertEqual(scheduler.completed_updates, 0)
        self.assertEqual(scheduler.pending_microbatches, 1)
        self.assertTrue(token.cancelled)


if __name__ == "__main__":
    unittest.main()
