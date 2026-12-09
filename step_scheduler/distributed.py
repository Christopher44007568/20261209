"""Worker executors and canonical-order distributed equivalence runner."""

from __future__ import annotations

import multiprocessing as mp
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from typing import Any, List, Optional, Sequence

from .accumulation import AccumulationRule
from .events import ListEventSink
from .optimizer import SGDWeightDecay
from .scheduler import CancellationToken, MicroBatchResult, StepScheduler, StepOutcome
from .workload import MicroBatchSpec, Sample, compute_gradient_sum


@dataclass
class TrainingRun:
    scheduler: StepScheduler
    final_parameters: List[float]
    events: List[object]
    final_outcome: Optional[StepOutcome]
    window_count: int
    worker_backend: str
    worker_count: int


class InlineWorkerPool:
    """Single-machine reference executor."""

    backend = "inline"

    def __init__(self, worker_count: int = 1) -> None:
        if worker_count != 1:
            raise ValueError("InlineWorkerPool is the one-worker reference")
        self.worker_count = 1

    def compute_window(
        self,
        specs: Sequence[MicroBatchSpec],
        parameters: Sequence[float],
    ) -> List[List[float]]:
        return [compute_gradient_sum(spec.samples, parameters) for spec in specs]

    def close(self) -> None:
        return None

    def __enter__(self) -> "InlineWorkerPool":
        return self

    def __exit__(self, exc_type, exc, traceback) -> None:
        self.close()


class ThreadWorkerPool:
    """Real thread workers; results are returned in canonical spec order."""

    backend = "threads"

    def __init__(self, worker_count: int) -> None:
        if worker_count < 1:
            raise ValueError("worker_count must be >= 1")
        self.worker_count = int(worker_count)
        self._executor = ThreadPoolExecutor(
            max_workers=self.worker_count,
            thread_name_prefix="step-scheduler-worker",
        )

    def compute_window(
        self,
        specs: Sequence[MicroBatchSpec],
        parameters: Sequence[float],
    ) -> List[List[float]]:
        futures = [
            self._executor.submit(compute_gradient_sum, spec.samples, parameters)
            for spec in specs
        ]
        return [future.result() for future in futures]

    def close(self) -> None:
        self._executor.shutdown(wait=True)

    def __enter__(self) -> "ThreadWorkerPool":
        return self

    def __exit__(self, exc_type, exc, traceback) -> None:
        self.close()


def _process_gradient(payload: tuple[Sequence[tuple[tuple[float, ...], float]], Sequence[float]]) -> List[float]:
    raw_samples, parameters = payload
    samples = [Sample(x=tuple(values), y=float(target)) for values, target in raw_samples]
    return compute_gradient_sum(samples, parameters)


class ProcessWorkerPool:
    """Optional OS-process worker pool for topology checks."""

    backend = "processes"

    def __init__(self, worker_count: int) -> None:
        if worker_count < 1:
            raise ValueError("worker_count must be >= 1")
        self.worker_count = int(worker_count)
        context = mp.get_context("fork")
        self._pool = context.Pool(processes=self.worker_count)

    def compute_window(
        self,
        specs: Sequence[MicroBatchSpec],
        parameters: Sequence[float],
    ) -> List[List[float]]:
        payloads = []
        for spec in specs:
            raw_samples = [
                (tuple(sample.x), sample.y)
                for sample in spec.samples
            ]
            payloads.append((raw_samples, list(parameters)))
        return self._pool.map(_process_gradient, payloads)

    def close(self) -> None:
        self._pool.close()
        self._pool.join()

    def __enter__(self) -> "ProcessWorkerPool":
        return self

    def __exit__(self, exc_type, exc, traceback) -> None:
        self.close()


def run_windowed_training(
    specs: Sequence[MicroBatchSpec],
    config: Any,
    rule: AccumulationRule,
    initial_parameters: Sequence[float],
    worker_pool: Optional[Any] = None,
    event_sink: Optional[ListEventSink] = None,
    cancel_token: Optional[CancellationToken] = None,
) -> TrainingRun:
    """Run one deterministic scenario.

    Each planned accumulation window is computed by the supplied worker pool
    against the same current parameters.  Gradient results are then fed to the
    scheduler in canonical sequence order, so worker topology cannot change
    summation order or boundary decisions.
    """
    pool = worker_pool or InlineWorkerPool(1)
    parameters = [float(value) for value in initial_parameters]
    optimizer = SGDWeightDecay(parameters)
    sink = event_sink or ListEventSink()
    scheduler = StepScheduler(
        config=config,
        rule=rule,
        optimizer=optimizer,
        event_sink=sink,
        cancel_token=cancel_token,
    )

    windows = rule.plan_windows(specs)
    for window in windows:
        gradients = pool.compute_window(window, scheduler.optimizer.parameters)
        if len(gradients) != len(window):
            raise RuntimeError("worker pool returned the wrong number of gradients")
        for spec, gradient in zip(window, gradients):
            scheduler.record(
                MicroBatchResult(
                    sequence_id=spec.sequence_id,
                    sample_count=spec.sample_count,
                    gradient=gradient,
                    worker_id=None,
                )
            )

    final_outcome = scheduler.finish()
    return TrainingRun(
        scheduler=scheduler,
        final_parameters=list(scheduler.optimizer.parameters),
        events=list(sink.events),
        final_outcome=final_outcome,
        window_count=len(windows),
        worker_backend=getattr(pool, "backend", "unknown"),
        worker_count=getattr(pool, "worker_count", 1),
    )
