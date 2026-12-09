"""Threaded execution driver for the parameter service."""

from __future__ import annotations

import threading
import time
from dataclasses import dataclass, field
from typing import Callable

from .bounded import InFlightRegistry
from .exceptions import IntegrityViolationError
from .guards import IntegrityGuard
from .server import ParameterServer
from .vectors import Vector
from .worker import Worker, WorkerConfig


DeltaFn = Callable[[int, Vector], Vector]


@dataclass
class RunStats:
    elapsed: float
    applied: int
    duplicates: int
    stale_retries: int
    rollbacks_blocked: int
    epoch_skips: int
    max_in_flight: int
    worker_stats: list[dict[str, int]] = field(default_factory=list)

    @property
    def updates_per_second(self) -> float:
        return self.applied / self.elapsed if self.elapsed > 0 else float("inf")


def run_threaded(
    server: ParameterServer,
    guard: IntegrityGuard,
    workers: int,
    updates_per_worker: int,
    delta_fn: DeltaFn,
    *,
    in_flight_capacity: int | None = None,
    compute_delay: float = 0.0,
    full_write_fn: Callable[[int, Vector], Vector] | None = None,
) -> RunStats:
    """Run workers on real OS threads and reconcile every update."""
    capacity = (
        workers if in_flight_capacity is None else in_flight_capacity
    )
    in_flight = InFlightRegistry(capacity, name="worker-in-flight")
    runner_workers = [
        Worker(
            WorkerConfig(worker_id=worker_id, updates=updates_per_worker),
            server,
            _maybe_delay(delta_fn, compute_delay),
            guard,
            in_flight,
            full_write_fn=full_write_fn,
        )
        for worker_id in range(workers)
    ]
    errors: list[BaseException] = []

    def target(worker: Worker) -> None:
        try:
            worker.run()
        except BaseException as exc:  # captured, re-raised in main thread
            errors.append(exc)

    threads = [
        threading.Thread(
            target=target, args=(worker,), name=f"param-worker-{idx}"
        )
        for idx, worker in enumerate(runner_workers)
    ]
    start = time.perf_counter()
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    elapsed = time.perf_counter() - start

    if errors:
        raise errors[0]

    stats = RunStats(
        elapsed=elapsed,
        applied=sum(worker.applied for worker in runner_workers),
        duplicates=sum(worker.duplicates for worker in runner_workers),
        stale_retries=sum(worker.stale_retries for worker in runner_workers),
        rollbacks_blocked=sum(
            worker.rollbacks_blocked for worker in runner_workers
        ),
        epoch_skips=sum(worker.epoch_skips for worker in runner_workers),
        max_in_flight=in_flight.max_seen,
        worker_stats=[
            {
                "worker_id": worker.config.worker_id,
                "applied": worker.applied,
                "duplicates": worker.duplicates,
                "stale_retries": worker.stale_retries,
                "rollbacks_blocked": worker.rollbacks_blocked,
                "epoch_skips": worker.epoch_skips,
            }
            for worker in runner_workers
        ],
    )
    expected = workers * updates_per_worker
    reconciled = (
        stats.applied
        + stats.duplicates
        + stats.epoch_skips
    )
    if reconciled != expected:
        raise IntegrityViolationError(
            f"update reconciliation failed: {reconciled} settled vs "
            f"{expected} assigned"
        )
    return stats


def _maybe_delay(
    delta_fn: DeltaFn, compute_delay: float
) -> DeltaFn:
    if compute_delay <= 0:
        return delta_fn

    def delayed(worker_id: int, params: Vector) -> Vector:
        time.sleep(compute_delay)
        return delta_fn(worker_id, params)

    return delayed
