"""Deterministic logical-clock simulator of the bounded-staleness service.

Wall-clock thread benchmarks depend on OS scheduling, so they cannot provide
stable throughput evidence.  This simulator reproduces the service semantics
on a discrete event clock with a seeded, fully declared compute-time model.

Two regimes share the same update arithmetic and sample schedule:

* ``staleness == 0`` -- Bulk Synchronous Parallel.  Every round all workers
  compute in parallel (the round pays the slowest worker's compute time),
  then updates are committed in canonical round-robin order.  The arithmetic
  is identical to :func:`synchronous_reference`, so the trajectories match
  bit-for-bit while the clock still accounts for parallel compute and the
  straggler penalty.
* ``staleness > 0`` -- Stale Synchronous Parallel.  A worker may commit round
  ``k`` only while ``k - min(committed_rounds) <= staleness``; a worker that
  reaches the horizon blocks until the slowest worker advances.  The gate is
  always resolvable (the slowest worker is never gated), so the run is
  deadlock-free, performs no wasted recomputation and never drops an update.

The speed-up ``makespan(s=0) / makespan(s)`` is therefore reproducible and
attributes the gain honestly to amortizing straggler idle time, never to
unbounded buffering or dropped updates.
"""

from __future__ import annotations

import heapq
import random
from dataclasses import dataclass, field
from typing import Callable

from .vectors import Vector, axpy, copy
from .workload import QuadraticWorkload


DeltaFn = Callable[[int, int, Vector], Vector]
DurationFn = Callable[[int, int], float]


def _seed_key(seed: int, worker: int, round_index: int) -> int:
    return ((seed & 0xFFFF) << 40) | ((worker & 0xFFFF) << 20) | (
        round_index & 0xFFFFF
    )


def jittered_duration(
    base: float = 1.0, jitter: float = 0.5, seed: int = 11
) -> DurationFn:
    """Symmetric seeded compute durations in ``base * [1-j, 1+j]``."""

    def duration(worker: int, round_index: int) -> float:
        rng = random.Random(_seed_key(seed, worker, round_index))
        return base * (1.0 + rng.uniform(-jitter, jitter))

    return duration


def straggler_duration(
    fast: float = 0.5,
    slow: float = 3.5,
    slow_prob: float = 0.15,
    seed: int = 11,
) -> DurationFn:
    """Bimodal seeded durations modelling occasional heavy stragglers."""

    def duration(worker: int, round_index: int) -> float:
        rng = random.Random(_seed_key(seed, worker, round_index))
        return slow if rng.random() < slow_prob else fast

    return duration


@dataclass(order=True)
class _ComputeDone:
    time: float
    seq: int
    worker: int = field(compare=False)
    round_index: int = field(compare=False)
    snapshot: Vector = field(compare=False)


@dataclass
class SimResult:
    params: Vector
    makespan: float
    applied: int
    blocked_events: int
    loss_trace: list[tuple[int, float]]
    commit_log: list[tuple[int, int, int]]

    @property
    def throughput(self) -> float:
        return (
            self.applied / self.makespan
            if self.makespan > 0
            else float("inf")
        )


class DeterministicSimulator:
    """Event-driven simulator with exact BSP/SSP staleness semantics."""

    def __init__(
        self,
        initial_params: Vector | list[float],
        staleness: int,
        workers: int,
        updates_per_worker: int,
        delta_fn: DeltaFn,
        *,
        duration_fn: DurationFn | None = None,
        compute_time: float = 1.0,
        jitter: float = 0.0,
        seed: int = 11,
        workload_for_loss: QuadraticWorkload | None = None,
    ) -> None:
        if staleness < 0:
            raise ValueError("staleness must be non-negative")
        self._params = copy(initial_params)
        self._staleness = staleness
        self._workers = workers
        self._updates_per_worker = updates_per_worker
        self._delta_fn = delta_fn
        self._duration_fn = (
            duration_fn
            if duration_fn is not None
            else jittered_duration(compute_time, jitter, seed)
        )
        self._workload = workload_for_loss

    def run(self) -> SimResult:
        if self._staleness == 0:
            return self._run_bsp()
        return self._run_ssp()

    # ------------------------------------------------------------- BSP (s=0)
    def _run_bsp(self) -> SimResult:
        params = self._params
        commit_log: list[tuple[int, int, int]] = []
        loss_trace: list[tuple[int, float]] = []
        makespan = 0.0
        version = 0
        for round_index in range(self._updates_per_worker):
            # Parallel compute: the round lasts as long as the slowest worker.
            makespan += max(
                self._duration_fn(worker, round_index)
                for worker in range(self._workers)
            )
            # Canonical round-robin commit order, identical arithmetic to the
            # sequential synchronous reference.
            for worker in range(self._workers):
                delta = self._delta_fn(worker, round_index, params)
                axpy(params, delta)
                version += 1
                commit_log.append((worker, round_index, version))
            if self._workload is not None:
                loss_trace.append(
                    (version, self._workload.loss(params))
                )
        return SimResult(
            params=copy(params),
            makespan=makespan,
            applied=version,
            blocked_events=0,
            loss_trace=loss_trace,
            commit_log=commit_log,
        )

    # ---------------------------------------------------------- SSP (s > 0)
    def _run_ssp(self) -> SimResult:
        params = self._params
        committed = [0] * self._workers  # rounds committed per worker
        applied_ids: set[tuple[int, int]] = set()
        commit_log: list[tuple[int, int, int]] = []
        loss_trace: list[tuple[int, float]] = []
        blocked = [0]
        version = 0
        makespan = 0.0
        clock_heap: list[_ComputeDone] = []
        parked: list[_ComputeDone] = []
        sequence = 0

        def start_compute(
            worker: int, round_index: int, ready_time: float
        ) -> None:
            nonlocal sequence
            finish = ready_time + self._duration_fn(worker, round_index)
            heapq.heappush(
                clock_heap,
                _ComputeDone(
                    time=finish,
                    seq=sequence,
                    worker=worker,
                    round_index=round_index,
                    snapshot=copy(params),
                ),
            )
            sequence += 1

        for worker in range(self._workers):
            start_compute(worker, 0, 0.0)

        def gate_open(round_index: int) -> bool:
            return round_index - min(committed) <= self._staleness

        total = self._workers * self._updates_per_worker
        guard = 0
        while clock_heap or parked:
            guard += 1
            if guard > total * 32:
                raise RuntimeError(
                    "SSP simulator stopped making progress: "
                    f"heap={len(clock_heap)} parked={len(parked)}"
                )
            event = self._pop_committable(
                clock_heap, parked, gate_open, blocked
            )
            if event is None:
                # All available work is parked behind the clock gate.  The
                # slowest worker still has compute in flight, so advancing
                # the clock will eventually open the gate.
                if not clock_heap:  # pragma: no cover - defensive
                    raise RuntimeError("SSP deadlock: no runnable compute")
                continue
            makespan = max(makespan, event.time)
            update_id = (event.worker, event.round_index)
            if update_id in applied_ids:  # pragma: no cover - defensive
                continue
            delta = self._delta_fn(
                event.worker, event.round_index, event.snapshot
            )
            axpy(params, delta)
            version += 1
            committed[event.worker] += 1
            applied_ids.add(update_id)
            commit_log.append((event.worker, event.round_index, version))
            if (
                self._workload is not None
                and version % self._workers == 0
            ):
                loss_trace.append((version, self._workload.loss(params)))
            following = event.round_index + 1
            if following < self._updates_per_worker:
                start_compute(event.worker, following, makespan)

        if len(applied_ids) != total:
            raise RuntimeError(
                f"simulator applied {len(applied_ids)} of {total} updates"
            )
        return SimResult(
            params=copy(params),
            makespan=makespan,
            applied=total,
            blocked_events=blocked[0],
            loss_trace=loss_trace,
            commit_log=commit_log,
        )

    def _pop_committable(
        self,
        clock_heap: list[_ComputeDone],
        parked: list[_ComputeDone],
        gate_open,
        blocked: list[int],
    ) -> _ComputeDone | None:
        # Parked (earlier-arriving) events get priority once their gate opens,
        # which keeps waiting fair and prevents worker starvation.
        for index, event in enumerate(parked):
            if gate_open(event.round_index):
                return parked.pop(index)
        while clock_heap:
            event = heapq.heappop(clock_heap)
            if gate_open(event.round_index):
                return event
            parked.append(event)
            blocked[0] += 1
        return None
