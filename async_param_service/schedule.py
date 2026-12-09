"""Shared deterministic sample schedule.

The synchronous reference and every asynchronous configuration must draw
the same sequence of data samples for a given ``(worker, update_index)``
pair, otherwise trajectory differences come from the data order rather than
from staleness.  A seeded :class:`random.Random` keyed by the pair gives a
canonical, reproducible mapping with no shared mutable RNG state.
"""

from __future__ import annotations

import random


class SampleSchedule:
    """Deterministic ``(worker, update_index) -> sample row`` mapping."""

    def __init__(self, sample_count: int, seed: int = 20261209) -> None:
        self.sample_count = sample_count
        self.seed = seed

    def row_for(self, worker_id: int, update_index: int) -> int:
        key = (
            ((self.seed & 0xFFFF) << 40)
            | ((worker_id & 0xFFFF) << 20)
            | (update_index & 0xFFFFF)
        )
        rng = random.Random(key)
        return rng.randrange(self.sample_count)

    def make_delta_fn(self, workload):
        """Indexed callback: ``(worker_id, update_index, params) -> delta``."""

        def fn(worker_id: int, update_index: int, params):
            row = self.row_for(worker_id, update_index)
            return workload.delta(params, row)

        return fn

    def make_worker_delta_fn(self, workload):
        """Counter callback for real workers: ``(worker_id, params) -> delta``.

        Each worker processes updates in index order, so a local counter
        reproduces the same mapping as the indexed callback.
        """
        counters = {}

        def fn(worker_id: int, params):
            update_index = counters.get(worker_id, 0)
            counters[worker_id] = update_index + 1
            row = self.row_for(worker_id, update_index)
            return workload.delta(params, row)

        return fn
