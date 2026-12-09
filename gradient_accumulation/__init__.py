"""Exact, standalone gradient accumulation for small-batch training."""

from .accumulator import AccumulationResult, GradientAccumulator
from .experiment import BenchmarkConfig, ExperimentReport, run_experiment
from .model import MLP, Params, make_synthetic_batch, parameter_max_abs_diff
from .optimizer import SGD

__all__ = [
    "AccumulationResult",
    "BenchmarkConfig",
    "ExperimentReport",
    "GradientAccumulator",
    "MLP",
    "Params",
    "SGD",
    "make_synthetic_batch",
    "parameter_max_abs_diff",
    "run_experiment",
]
