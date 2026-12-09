"""Exact multi-worker sparse embedding-bag training layer.

The package uses only the Python standard library.  Feature IDs are stored
as signed 64-bit integers; ``-1`` is the conventional missing-feature sentinel
and ``None`` in Python input is normalized to that sentinel.
"""

from .bags import BagData, BagShard, prepare_bag_data, split_into_shards
from .hashing import MISSING_ID, splitmix64, stable_shard
from .layer import SparseEmbeddingBagLayer, TrainingResult
from .reference import DenseEmbeddingBagReference, seed_layer_from_reference
from .tables import SparseTable, UpdateCoalescer

__version__ = "0.1.0"

__all__ = [
    "BagData",
    "BagShard",
    "DenseEmbeddingBagReference",
    "MISSING_ID",
    "SparseEmbeddingBagLayer",
    "SparseTable",
    "TrainingResult",
    "UpdateCoalescer",
    "prepare_bag_data",
    "seed_layer_from_reference",
    "split_into_shards",
    "splitmix64",
    "stable_shard",
]
