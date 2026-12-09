"""Streaming weighted statistics with mergeable chunk summaries.

The public surface has two objects:

* :class:`WeightedStats` accumulates weighted samples online; repeated
  ``update_id`` values are applied once, so retried writes stay idempotent.
* :class:`WeightedSummary` is the serialisable, mergeable chunk result.
  :meth:`WeightedSummary.merge_summaries` deduplicates on ``chunk_id`` and
  combines independent partitions with the parallel weighted-Welford formula.

Both use Kahan-compensated weight sums and numerically stable variance
recurrences, keeping relative error well below 0.1 % even when individual
weights span many orders of magnitude.
"""

from .core import (
    WeightedStats,
    WeightedStatsError,
    WeightedSummary,
    relative_error,
)

__all__ = [
    "WeightedStats",
    "WeightedSummary",
    "WeightedStatsError",
    "relative_error",
]

__version__ = "0.1.0"
