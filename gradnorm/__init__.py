"""Streaming, shard-safe gradient norm statistics.

The public API is intentionally small:

* :class:`GradientNormAccumulator` sums squared gradient values with
  high precision and can merge independent shard states.
* :class:`StreamingGradientNorm` adds arbitrary tumbling windows on top of
  that accumulator while keeping a fixed-size state.
"""

from gradnorm.accumulator import GradientNormAccumulator, NormAccumulator
from gradnorm.streaming import (
    GradientNormStats,
    StreamingGradientNorm,
    WindowResult,
)

__all__ = [
    "GradientNormAccumulator",
    "GradientNormStats",
    "NormAccumulator",
    "StreamingGradientNorm",
    "WindowResult",
]

__version__ = "0.1.0"
