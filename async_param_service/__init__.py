"""Bounded-staleness asynchronous parameter update service.

Standard-library-only implementation providing:

* bounded staleness with an exact version gate (staleness 0/2/4/...);
* exactly-once update application via a bounded replay cache;
* worker rollback protection for full-parameter writes;
* epoch-based version switching and replay-cache invalidation;
* bounded in-flight buffers with back-pressure (no unbounded queues, no
  silent update drops);
* integrity guards that invalidate a run on parameter rollback, duplicate
  accumulation or loss oscillation;
* a deterministic logical-clock simulator for reproducible throughput
  evidence alongside a real-threaded runner.
"""

from .bounded import BoundedQueue, InFlightRegistry
from .exceptions import (
    AsyncParamError,
    DuplicateUpdateError,
    EpochExpiredError,
    IntegrityViolationError,
    ReplayCacheFullError,
    RollbackRejectedError,
    StaleUpdateError,
)
from .guards import IntegrityGuard, LossOscillationGuard
from .reference import ReferenceResult, synchronous_reference
from .runner import RunStats, run_threaded
from .server import ParameterServer, ServerMetrics, Snapshot
from .simulator import DeterministicSimulator, SimResult
from .schedule import SampleSchedule
from .simulator import straggler_duration
from .vectors import relative_distance, vector
from .worker import Worker, WorkerConfig
from .workload import (
    FixedDeltaWorkload,
    FullBatchQuadratic,
    QuadraticWorkload,
    fixed_delta_workload,
)

__all__ = [
    "AsyncParamError",
    "StaleUpdateError",
    "DuplicateUpdateError",
    "RollbackRejectedError",
    "EpochExpiredError",
    "IntegrityViolationError",
    "ReplayCacheFullError",
    "ParameterServer",
    "ServerMetrics",
    "Snapshot",
    "Worker",
    "WorkerConfig",
    "BoundedQueue",
    "InFlightRegistry",
    "IntegrityGuard",
    "LossOscillationGuard",
    "QuadraticWorkload",
    "FullBatchQuadratic",
    "FixedDeltaWorkload",
    "fixed_delta_workload",
    "SampleSchedule",
    "straggler_duration",
    "synchronous_reference",
    "ReferenceResult",
    "DeterministicSimulator",
    "SimResult",
    "RunStats",
    "run_threaded",
    "relative_distance",
    "vector",
]
