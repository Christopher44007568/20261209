import unittest

from async_param_service import (
    DeterministicSimulator,
    FullBatchQuadratic,
    LossOscillationGuard,
    SampleSchedule,
    fixed_delta_workload,
    relative_distance,
    straggler_duration,
    synchronous_reference,
    vector,
)
from async_param_service.vectors import axpy


class ReferenceEquivalenceTests(unittest.TestCase):
    def test_strict_sync_simulator_matches_reference_bit_for_bit(self):
        workload = FullBatchQuadratic.create(dim=8, samples=20)
        initial = vector(size=8, fill=0.1)
        reference = synchronous_reference(
            initial, workload, workers=8, updates_per_worker=200
        )
        result = DeterministicSimulator(
            initial,
            0,
            8,
            200,
            workload.delta,
            duration_fn=straggler_duration(seed=11),
        ).run()
        self.assertEqual(relative_distance(result.params, reference.params), 0.0)

    def test_bounded_staleness_within_accuracy_tolerance(self):
        workload = FullBatchQuadratic.create(dim=8, samples=20)
        initial = vector(size=8, fill=0.1)
        duration = straggler_duration(seed=11)
        reference = synchronous_reference(
            initial, workload, workers=8, updates_per_worker=400
        )
        baseline = DeterministicSimulator(
            initial, 0, 8, 400, workload.delta, duration_fn=duration
        ).run()
        for staleness in (2, 4):
            result = DeterministicSimulator(
                initial,
                staleness,
                8,
                400,
                workload.delta,
                duration_fn=duration,
            ).run()
            self.assertLessEqual(
                relative_distance(result.params, reference.params), 1e-4
            )
            self.assertGreaterEqual(
                baseline.makespan / result.makespan, 1.6
            )

    def test_fixed_deltas_exact_at_every_staleness(self):
        workers, rounds, dim = 6, 120, 6
        workload = fixed_delta_workload(dim, workers, rounds)
        expected = vector(size=dim)
        for delta in workload.deltas:
            axpy(expected, delta)
        for staleness in (0, 2, 4):
            def delta_fn(worker, round_index, _params):
                return workload.deltas[worker * rounds + round_index]

            result = DeterministicSimulator(
                vector(size=dim),
                staleness,
                workers,
                rounds,
                delta_fn,
                duration_fn=straggler_duration(seed=11),
            ).run()
            self.assertLessEqual(
                relative_distance(result.params, expected), 1e-12
            )
            self.assertEqual(result.applied, workers * rounds)

    def test_schedule_is_deterministic(self):
        schedule = SampleSchedule(10, seed=7)
        first = [schedule.row_for(w, k) for w in range(4) for k in range(5)]
        second = [schedule.row_for(w, k) for w in range(4) for k in range(5)]
        self.assertEqual(first, second)


class LossGuardTests(unittest.TestCase):
    def test_oscillation_trips_but_convergence_does_not(self):
        guard = LossOscillationGuard(window=6)
        with self.assertRaises(Exception):
            for value in (1.0, 0.9, 1.2, 0.8, 1.1, 0.75, 1.05):
                guard.observe(value)
        healthy = LossOscillationGuard(window=6)
        for value in (10, 8, 6.4, 5.1, 4.1, 3.3, 2.6, 2.1, 1.7):
            healthy.observe(value)
        self.assertTrue(healthy.valid)


if __name__ == "__main__":
    unittest.main()
