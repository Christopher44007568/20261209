"""Multi-worker sparse embedding-bag training layer."""

from __future__ import annotations

import os
from array import array
from typing import Optional, Sequence

from .bags import BagShard, as_float_array, prepare_bag_data, split_into_shards
from .hashing import MISSING_ID
from .tables import SparseTable
from .workers import (
    InlinePool,
    ProcessPool,
    ShardResult,
    ThreadPool,
    run_process_shard,
    run_shard,
)


class TrainingResult:
    """Outputs and optional row-major gradients for the layer's exact ID rows."""

    __slots__ = ("outputs", "gradients", "counts", "table", "results", "num_bags")

    def __init__(
        self,
        outputs: array,
        gradients: Optional[array],
        counts: array,
        table: SparseTable,
        results: Sequence[ShardResult],
        num_bags: int,
    ) -> None:
        self.outputs = outputs
        self.gradients = gradients
        self.counts = counts
        self.table = table
        self.results = results
        self.num_bags = num_bags

    def gradient_for_id(self, feature_id: int) -> Optional[list[float]]:
        if self.gradients is None:
            return None
        row = self.table.row_for(feature_id)
        if row < 0:
            return None
        base = row * self.table.dim
        return [float(self.gradients[base + d]) for d in range(self.table.dim)]

    def count_for_id(self, feature_id: int) -> int:
        row = self.table.row_for(feature_id)
        return 0 if row < 0 else int(self.counts[row])

    def parameter_for_id(self, feature_id: int) -> Optional[list[float]]:
        row = self.table.row_for(feature_id)
        if row < 0:
            return None
        base = row * self.table.dim
        return [float(self.table.params[base + d]) for d in range(self.table.dim)]


class SparseEmbeddingBagLayer:
    """Sparse embedding bag with exact ID semantics and deterministic reduction.

    Worker backends:

    * ``inline``: execute shards in the calling process.
    * ``thread``: run shard scans in a thread pool; shards are independent and
      do not mutate the shared table.
    * ``process``: use forked worker processes and compact array results.

    Shard completion order never affects the result.  Results are merged in a
    canonical order derived from global bag indices and shard names.
    """

    def __init__(
        self,
        dim: int,
        dtype: str = "f",
        seed: int = 0,
        num_workers: Optional[int] = None,
        backend: str = "inline",
        initial_capacity: int = 32,
        slot_hasher=None,
    ) -> None:
        if backend not in ("inline", "thread", "process"):
            raise ValueError("backend must be 'inline', 'thread', or 'process'")
        self.dim = int(dim)
        self.backend = backend
        self.num_workers = max(
            1,
            int(num_workers if num_workers is not None else (os.cpu_count() or 1)),
        )
        self.table = SparseTable(
            dim=self.dim,
            dtype=dtype,
            seed=seed,
            initial_capacity=initial_capacity,
            slot_hasher=slot_hasher,
        )

    def prepare_batch(
        self,
        ids,
        offsets: Sequence[int],
        weights=None,
        mode: str = "sum",
        missing_id: int = MISSING_ID,
    ):
        return prepare_bag_data(ids, offsets, weights, mode, missing_id)

    def split_batch(self, data, grad_output: array, num_shards: int) -> list[BagShard]:
        return split_into_shards(data, grad_output, self.dim, num_shards)

    def train_batch(
        self,
        ids,
        offsets: Sequence[int],
        grad_output,
        lr: Optional[float] = 0.01,
        weights=None,
        mode: str = "sum",
        missing_id: int = MISSING_ID,
        num_shards: Optional[int] = None,
        return_gradients: bool = True,
    ) -> TrainingResult:
        data = self.prepare_batch(ids, offsets, weights, mode, missing_id)
        grad = as_float_array(grad_output, "d", "grad_output")
        expected = data.num_bags * self.dim
        if len(grad) != expected:
            raise ValueError(
                f"grad_output length {len(grad)} != {data.num_bags} bags * {self.dim}"
            )
        if num_shards is None:
            num_shards = self.num_workers if self.backend != "inline" else 1
        shards = self.split_batch(data, grad, int(num_shards))
        return self.train_shards(shards, lr=lr, return_gradients=return_gradients)

    @staticmethod
    def _canonical_order(shards: Sequence[BagShard]) -> list[int]:
        seen_bags: set[int] = set()
        max_bag = -1
        keys = []
        for index, shard in enumerate(shards):
            first = None
            last = None
            for value in shard.bag_indices:
                bag_index = int(value)
                if bag_index in seen_bags:
                    raise ValueError(f"duplicate global bag index {bag_index}")
                seen_bags.add(bag_index)
                max_bag = max(max_bag, bag_index)
                first = bag_index if first is None else min(first, bag_index)
                last = bag_index if last is None else max(last, bag_index)
            keys.append((first if first is not None else 1 << 60, last or 0, shard.name, index))
        order = sorted(range(len(shards)), key=lambda index: keys[index])
        return order, max_bag + 1

    def train_shards(
        self,
        shards: Sequence[BagShard],
        lr: Optional[float] = 0.01,
        return_gradients: bool = True,
    ) -> TrainingResult:
        if not shards:
            raise ValueError("at least one BagShard is required")

        order, num_bags = self._canonical_order(shards)
        ordered = [shards[index] for index in order]

        # Registration is a single exact-ID pass.  Worker scans only read the
        # table, so process workers can safely inherit it through fork.
        for shard in ordered:
            missing_id = shard.data.missing_id
            for feature_id in shard.data.ids:
                if int(feature_id) != missing_id:
                    self.table.insert(int(feature_id))

        keep_gradients = return_gradients or lr is not None
        gradients = (
            array("d", [0.0]) * (self.table.size * self.dim)
            if keep_gradients
            else None
        )

        outputs = array("d", [0.0]) * (num_bags * self.dim)

        def merge_result(shard: BagShard, result: ShardResult) -> None:
            for local_bag, global_bag in enumerate(shard.bag_indices):
                output_base = local_bag * self.dim
                global_base = int(global_bag) * self.dim
                for dimension in range(self.dim):
                    outputs[global_base + dimension] = result.outputs[
                        output_base + dimension
                    ]

            coalescer = result.coalescer
            for local_row in range(coalescer.size):
                feature_id = int(coalescer.ids[local_row])
                table_row = self.table.row_for(feature_id)
                if table_row < 0:
                    raise RuntimeError(f"merged update for missing ID {feature_id}")

                occurrence_count = int(coalescer.counts[local_row])
                self.table.counts[table_row] = (
                    int(self.table.counts[table_row]) + occurrence_count
                )

                if gradients is not None:
                    gradient_base = local_row * self.dim
                    table_base = table_row * self.dim
                    for dimension in range(self.dim):
                        gradients[table_base + dimension] += coalescer.grads[
                            gradient_base + dimension
                        ]

        if self.backend == "process":
            pool = ProcessPool(self.num_workers, self.table)
            try:
                result_iterator = pool.pool.imap(run_process_shard, ordered)
                for shard, result in zip(ordered, result_iterator):
                    merge_result(shard, result)
            finally:
                pool.close()
        elif self.backend == "thread":
            pool = ThreadPool(self.num_workers)
            try:
                result_iterator = pool.map(
                    lambda shard: run_shard(shard, self.table), ordered
                )
                for shard, result in zip(ordered, result_iterator):
                    merge_result(shard, result)
            finally:
                pool.close()
        else:
            for shard in ordered:
                merge_result(shard, run_shard(shard, self.table))

        if lr is not None:
            learning_rate = float(lr)
            if gradients is None:  # pragma: no cover - keep_gradients implies allocated
                raise RuntimeError("internal gradient buffer missing")
            for row in range(self.table.size):
                base = row * self.dim
                for dimension in range(self.dim):
                    index = base + dimension
                    self.table.params[index] = (
                        float(self.table.params[index])
                        - learning_rate * float(gradients[index])
                    )

        returned_gradients = gradients if return_gradients else None
        return TrainingResult(
            outputs=outputs,
            gradients=returned_gradients,
            counts=self.table.counts,
            table=self.table,
            results=[],
            num_bags=num_bags,
        )

    def memory_report(self) -> dict[str, int | float]:
        effective = self.table.effective_embedding_bytes()
        used = self.table.memory_bytes()
        return {
            "unique_ids": self.table.size,
            "dim": self.dim,
            "dtype_bytes": self.table.itemsize,
            "embedding_bytes": effective,
            "table_bytes": used,
            "overhead_ratio": self.table.storage_overhead_ratio(),
            "capacity_slots": self.table.capacity,
            "probe_steps": self.table.probe_steps,
            "resize_count": self.table.resize_count,
        }
