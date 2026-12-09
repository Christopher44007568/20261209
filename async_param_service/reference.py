"""Fully reproducible sequential (strictly synchronous) reference execution.

The reference applies the exact same sequence of updates one at a time with
zero concurrency and zero staleness.  Its output is the ground truth against
which every asynchronous configuration is compared.  Scheduling order is
canonical round-robin across workers with a seeded RNG for sample
selection, so repeated runs reproduce bit-for-bit identical trajectories.
"""

from __future__ import annotations

from dataclasses import dataclass

from .schedule import SampleSchedule
from .vectors import Vector, axpy, copy
from .workload import (
    FixedDeltaWorkload,
    FullBatchQuadratic,
    QuadraticWorkload,
)


@dataclass
class ReferenceResult:
    params: Vector
    loss_trace: list[float]
    applied_updates: int


def synchronous_reference(
    initial_params: Vector | list[float],
    workload: QuadraticWorkload | FixedDeltaWorkload,
    workers: int,
    updates_per_worker: int,
    *,
    seed: int = 20261209,
    loss_every: int = 1,
) -> ReferenceResult:
    """Run the canonical strict-sync trajectory."""
    params = copy(initial_params)
    loss_trace: list[float] = []
    schedule = (
        SampleSchedule(workload.sample_count(), seed=seed)
        if isinstance(workload, QuadraticWorkload)
        else None
    )
    sample_count = (
        workload.sample_count()
        if isinstance(workload, QuadraticWorkload)
        else 0
    )
    applied = 0
    for step in range(updates_per_worker):
        for worker_id in range(workers):
            if isinstance(workload, FixedDeltaWorkload):
                index = worker_id * updates_per_worker + step
                delta = workload.deltas[index]
            elif isinstance(workload, FullBatchQuadratic):
                delta = workload.delta(worker_id, step, params)
            else:
                row_index = schedule.row_for(worker_id, step)
                delta = workload.delta(params, row_index)
            axpy(params, delta)
            applied += 1
        if isinstance(workload, QuadraticWorkload) and (
            step % loss_every == 0 or step == updates_per_worker - 1
        ):
            loss_trace.append(workload.loss(params))
        elif isinstance(workload, FullBatchQuadratic) and (
            step % loss_every == 0 or step == updates_per_worker - 1
        ):
            loss_trace.append(workload.loss(params))
    return ReferenceResult(params, loss_trace, applied)
