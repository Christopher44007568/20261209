"""scale_control -- deterministic scale control for low-precision training.

Public entry points:

* :class:`AdaptiveScaleController` / :class:`FixedScaleController` -- the
  scale policy (pure function of globally reduced gradient statistics);
* :class:`DeterministicMesh` -- dependency-free 2/4/8-node collective and
  dropout simulation;
* :class:`DistributedStressRunner` / :func:`run_topologies` /
  :func:`compare_topologies` -- replay the stress script and prove
  cross-node identity of decisions and optimizer snapshots;
* :func:`run_equivalence` / :func:`equivalence_report` -- 1e-6 parameter
  equivalence versus the FP64 high-precision path;
* :func:`module_overhead_report` -- the <=5% resource overhead gate.

Run the full acceptance check with ``python3 -m scale_control verify``.
"""

from __future__ import annotations

from .checkpoint import load_json, save_json_atomic
from .collectives import DeterministicMesh, Membership, TorchCollective
from .controller import (
    ACTION_COMMIT,
    ACTION_SKIP_DROPOUT,
    ACTION_SKIP_OVERFLOW,
    AdaptiveScaleController,
    ControllerConfig,
    FixedScaleController,
    ScaleController,
    Verdict,
    build_controller,
)
from .dtypes import (
    FP16,
    FP16_MAX_FINITE,
    LowPrecisionSpec,
    exponent_for_ceiling,
    fp16_cast,
    fp16_scalar_round,
    scaled_overflow,
)
from .equivalence import (
    EQUIVALENCE_TOLERANCE,
    EquivalenceResult,
    equivalence_report,
    max_relative_parameter_gap,
    run_equivalence,
    coherent_gradient_stream,
)
from .lowprec import (
    MODE_EXACT,
    MODE_FP16,
    ScaledLowPrecisionKernel,
    all_finite,
    vector_max_abs,
)
from .optimizer import SGD
from .resource import deep_size_bytes, module_overhead_report, process_max_rss_kib
from .scenario import (
    EVENT_DROPOUT,
    EVENT_NORMAL,
    EVENT_SPIKE,
    EVENT_TINY,
    EVENT_ZERO,
    ListGradientSource,
    RoundSpec,
    ScriptedGradientSource,
    build_schedule,
    default_drop_rounds,
    gradient_for_spec,
    make_direction,
)
from .trainer import (
    DistributedStressRunner,
    RoundRecord,
    RunResult,
    compare_topologies,
    run_topologies,
)

__version__ = "1.0.0"

__all__ = [
    "AdaptiveScaleController",
    "FixedScaleController",
    "ScaleController",
    "ControllerConfig",
    "Verdict",
    "build_controller",
    "ACTION_COMMIT",
    "ACTION_SKIP_OVERFLOW",
    "ACTION_SKIP_DROPOUT",
    "DeterministicMesh",
    "Membership",
    "TorchCollective",
    "FP16",
    "FP16_MAX_FINITE",
    "LowPrecisionSpec",
    "fp16_cast",
    "fp16_scalar_round",
    "scaled_overflow",
    "exponent_for_ceiling",
    "DistributedStressRunner",
    "RunResult",
    "RoundRecord",
    "run_topologies",
    "compare_topologies",
    "SGD",
    "ScaledLowPrecisionKernel",
    "MODE_EXACT",
    "MODE_FP16",
    "vector_max_abs",
    "all_finite",
    "build_schedule",
    "RoundSpec",
    "ScriptedGradientSource",
    "ListGradientSource",
    "gradient_for_spec",
    "make_direction",
    "default_drop_rounds",
    "EVENT_NORMAL",
    "EVENT_ZERO",
    "EVENT_TINY",
    "EVENT_SPIKE",
    "EVENT_DROPOUT",
    "run_equivalence",
    "equivalence_report",
    "coherent_gradient_stream",
    "max_relative_parameter_gap",
    "EquivalenceResult",
    "EQUIVALENCE_TOLERANCE",
    "module_overhead_report",
    "deep_size_bytes",
    "process_max_rss_kib",
    "save_json_atomic",
    "load_json",
    "__version__",
]
