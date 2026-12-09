"""Model score calibration aggregator.

Incrementally aggregates predicted scores and binary labels into fixed
score buckets, supports boundary changes, duplicate-sample upserts and
empty-bucket interpolation, and emits monotone calibrated rates.
"""

from .aggregator import (
    BucketStats,
    CalibrationAggregator,
    ece,
    monotonicity_violations,
)

__all__ = [
    "BucketStats",
    "CalibrationAggregator",
    "ece",
    "monotonicity_violations",
]
