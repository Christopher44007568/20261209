"""Online covariance statistics.

Public API:
    CovarianceAccumulator - streaming, mergeable covariance accumulator
    merge - merge two accumulators without mutating them
"""

from .accumulator import CovarianceAccumulator, merge

__all__ = ["CovarianceAccumulator", "merge"]
__version__ = "0.1.0"

