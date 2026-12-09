"""Multi-worker training aggregation components.

Handles loss/gradient aggregation when data shards have unequal
sample counts by using sample-count-weighted (sum-then-normalize)
aggregation instead of a naive mean of per-worker means.
"""

from .aggregator import aggregate_loss, aggregate_grads, aggregate
from .partition import uneven_shard_sizes, shard_slices
from .baseline import SingleProcessTrainer
from .trainer import MultiWorkerTrainer

__all__ = [
    "aggregate_loss",
    "aggregate_grads",
    "aggregate",
    "uneven_shard_sizes",
    "shard_slices",
    "SingleProcessTrainer",
    "MultiWorkerTrainer",
]
