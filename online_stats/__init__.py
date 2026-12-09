"""Numerically robust, mergeable online statistics.

The public accumulator can be updated one value at a time or in bulk.  Its
moments are expressed in scaled coordinates, so an update neither forms
``x**2`` nor subtracts two huge, nearly equal sums.  Chunks can be merged in
any order through the Chan/Welford parallel update formula.
"""

from .accumulator import OnlineStats, OnlineStatistics, StreamingStatistics

__all__ = [
    "OnlineStats",
    "OnlineStatistics",
    "StreamingStatistics",
]

