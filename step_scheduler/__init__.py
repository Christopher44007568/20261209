"""Deterministic training-step scheduling for single-machine and workers.

The package is intentionally standard-library only.  The scheduler owns the
update boundary, learning-rate/weight-decay trigger points and fixed-size
accumulation state; the math and worker execution are pluggable.
"""

from .accumulation import AccumulationRule
from .checkpoint import (
    CheckpointLoadError,
    load_training_checkpoint,
    save_training_checkpoint,
)
from .distributed import (
    InlineWorkerPool,
    ProcessWorkerPool,
    ThreadWorkerPool,
    run_windowed_training,
)
from .events import ListEventSink, ScheduleEvent, StepEvent
from .optimizer import SGDWeightDecay
from .schedule import ScheduleConfig
from .scheduler import (
    CancellationToken,
    MicroBatchResult,
    StepOutcome,
    StepScheduler,
    TrainingCancelled,
)
from .workload import (
    MicroBatchSpec,
    Sample,
    compute_gradient_sum,
    dynamic_sizes,
    initial_parameters,
    make_specs_from_sizes,
    make_samples,
)

__version__ = "0.1.0"

__all__ = [
    "AccumulationRule",
    "CheckpointLoadError",
    "CancellationToken",
    "InlineWorkerPool",
    "ListEventSink",
    "MicroBatchResult",
    "MicroBatchSpec",
    "ProcessWorkerPool",
    "Sample",
    "ScheduleConfig",
    "ScheduleEvent",
    "SGDWeightDecay",
    "StepEvent",
    "StepOutcome",
    "StepScheduler",
    "ThreadWorkerPool",
    "TrainingCancelled",
    "compute_gradient_sum",
    "dynamic_sizes",
    "initial_parameters",
    "load_training_checkpoint",
    "make_specs_from_sizes",
    "make_samples",
    "run_windowed_training",
    "save_training_checkpoint",
]
