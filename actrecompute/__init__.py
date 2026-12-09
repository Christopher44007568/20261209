"""actrecompute: selective activation recomputation with exact resume."""

from .config import ModelConfig, TrainConfig
from .counters import CancellationToken, RecomputeCounters
from .errors import CancellationRequested, CheckpointIntegrityError, ConfigurationError
from .memory import MemoryLedger, MemorySnapshot
from .optimizer import Adam
from .planning import (
    SELECTIVE,
    SAVE_ALL,
    UNIFORM,
    RecomputePlan,
    all_save_plan,
    build_plan,
    selective_plan,
    uniform_plan,
)
from .checkpoint import (
    load_checkpoint,
    load_intermediate_bundle,
    save_checkpoint,
    save_intermediate_bundle,
)
from .trainer import RecomputeTrainer, StepResult

__version__ = "1.0.0"

__all__ = [
    "ModelConfig",
    "TrainConfig",
    "CancellationToken",
    "RecomputeCounters",
    "CancellationRequested",
    "CheckpointIntegrityError",
    "ConfigurationError",
    "MemoryLedger",
    "MemorySnapshot",
    "Adam",
    "SELECTIVE",
    "SAVE_ALL",
    "UNIFORM",
    "RecomputePlan",
    "all_save_plan",
    "build_plan",
    "selective_plan",
    "uniform_plan",
    "RecomputeTrainer",
    "StepResult",
    "save_checkpoint",
    "load_checkpoint",
    "save_intermediate_bundle",
    "load_intermediate_bundle",
    "__version__",
]
