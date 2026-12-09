"""Fault-tolerant parallel reduction component.

Splits a dataset into deterministic shards, reduces each shard in a
worker process, tolerates a single worker exit by reassigning only the
lost shard, and guarantees every element is accumulated exactly once.
"""

from .coordinator import ReduceResult, reduce_sum

__all__ = ["ReduceResult", "reduce_sum"]
