"""Fixed-memory, transformation-stable quantile summaries.

The primary object is :class:`SlidingWindowQuantile`.  It keeps a fixed-size
circular window and a sorted multiset of that window, so quantile answers are
exact for the current window while resident state never grows with the number
of observed records.
"""

from .window import (
    DEFAULT_PERCENTILES,
    QuantileError,
    SlidingWindowQuantile,
    relative_error,
)

__all__ = [
    "DEFAULT_PERCENTILES",
    "QuantileError",
    "SlidingWindowQuantile",
    "relative_error",
]

__version__ = "0.1.0"
