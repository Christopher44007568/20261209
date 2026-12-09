"""Compact exact-ID tables.

IDs are never used as collision-free slot keys.  A slot stores a row index,
and every lookup compares the exact signed 64-bit ID in ``row_ids`` before
following linear-probe collisions.  Distinct IDs therefore cannot overwrite
one another or be returned from the wrong row.
"""

from __future__ import annotations

import math
from array import array
from typing import Callable, Optional

from .hashing import MISSING_ID, default_slot_hash

SlotHasher = Callable[[int, int], int]


class SparseTable:
    """Append-only embedding rows plus a compact open-addressing index."""

    def __init__(
        self,
        dim: int,
        dtype: str = "f",
        seed: int = 0,
        initial_capacity: int = 32,
        load_factor: float = 0.80,
        growth: float = 1.25,
        slot_hasher: Optional[SlotHasher] = None,
    ) -> None:
        if dim <= 0:
            raise ValueError("dim must be positive")
        if dtype not in ("f", "d"):
            raise ValueError("dtype must be 'f' (float32) or 'd' (float64)")
        if not 0.1 < load_factor <= 0.95:
            raise ValueError("load_factor must be in (0.1, 0.95]")
        if growth < 1.05:
            raise ValueError("growth must be at least 1.05")

        self.dim = int(dim)
        self.dtype = dtype
        self.itemsize = array(dtype).itemsize
        self.seed = int(seed) & ((1 << 64) - 1)
        self.load_factor = float(load_factor)
        self.growth = float(growth)
        self.slot_hasher = slot_hasher

        self.capacity = max(1, int(initial_capacity))
        self.row_ids = array("q")
        self.counts = array("Q")
        self.params = array(dtype)
        self.slot_rows = array("i", [-1]) * self.capacity
        self.size = 0
        self.probe_steps = 0
        self.resize_count = 0

    def _slot(self, feature_id: int, capacity: int) -> int:
        if self.slot_hasher is not None:
            return int(self.slot_hasher(feature_id, capacity)) % capacity
        return default_slot_hash(feature_id, capacity, self.seed)

    def _rehash(self, new_capacity: int) -> None:
        old_slots = self.slot_rows
        self.capacity = int(new_capacity)
        self.slot_rows = array("i", [-1]) * self.capacity
        for row in range(self.size):
            feature_id = int(self.row_ids[row])
            slot = self._slot(feature_id, self.capacity)
            while True:
                occupant = int(self.slot_rows[slot])
                if occupant == -1:
                    self.slot_rows[slot] = row
                    break
                self.probe_steps += 1
                slot = (slot + 1) % self.capacity
        self.resize_count += 1

    def insert(self, feature_id: int) -> tuple[int, bool]:
        """Insert an ID if absent; return ``(row, created)``."""
        feature_id = int(feature_id)
        if feature_id == MISSING_ID:
            raise ValueError("missing feature sentinel cannot be stored")

        if self.size + 1 > self.capacity * self.load_factor:
            new_capacity = max(
                self.capacity + 1,
                math.ceil(self.capacity * self.growth),
                math.ceil((self.size + 1) / self.load_factor),
            )
            self._rehash(new_capacity)

        slot = self._slot(feature_id, self.capacity)
        while True:
            row = int(self.slot_rows[slot])
            if row == -1:
                new_row = self.size
                self.row_ids.append(feature_id)
                self.counts.append(0)
                self.params.extend(array(self.dtype, [0.0]) * self.dim)
                self.slot_rows[slot] = new_row
                self.size += 1
                return new_row, True
            if int(self.row_ids[row]) == feature_id:
                return row, False
            self.probe_steps += 1
            slot = (slot + 1) % self.capacity

    def row_for(self, feature_id: int) -> int:
        """Return the exact row for an ID, or ``-1`` when absent."""
        feature_id = int(feature_id)
        slot = self._slot(feature_id, self.capacity)
        while True:
            row = int(self.slot_rows[slot])
            if row == -1:
                return -1
            if int(self.row_ids[row]) == feature_id:
                return row
            self.probe_steps += 1
            slot = (slot + 1) % self.capacity

    def set_row_values(self, row: int, values) -> None:
        values = array(self.dtype, values)
        if len(values) != self.dim:
            raise ValueError(f"expected {self.dim} values, got {len(values)}")
        base = row * self.dim
        self.params[base : base + self.dim] = values

    def id_to_row(self) -> dict[int, int]:
        return {int(feature_id): row for row, feature_id in enumerate(self.row_ids)}

    def memory_bytes(self) -> int:
        return sum(
            array_buffer_bytes(values)
            for values in (self.row_ids, self.counts, self.params, self.slot_rows)
        )

    def effective_embedding_bytes(self) -> int:
        return self.size * self.dim * self.itemsize

    def storage_overhead_ratio(self) -> float:
        effective = self.effective_embedding_bytes()
        if effective == 0:
            return 0.0
        return self.memory_bytes() / effective


class UpdateCoalescer:
    """Per-shard coalesced counts and float64 gradients for exact IDs."""

    def __init__(
        self,
        dim: int,
        grad_dtype: str = "d",
        initial_capacity: int = 16,
        slot_hasher: Optional[SlotHasher] = None,
    ) -> None:
        if dim <= 0:
            raise ValueError("dim must be positive")
        self.dim = int(dim)
        self.grad_dtype = grad_dtype
        self.slot_hasher = slot_hasher
        self.capacity = max(1, int(initial_capacity))
        self.ids = array("q")
        self.counts = array("Q")
        self.grads = array(grad_dtype)
        self.gradient_rows: list[list[float]] = []
        self.table_rows: list[int] = []
        self.slot_rows = array("i", [-1]) * self.capacity
        self.size = 0
        self.probe_steps = 0

    def _slot(self, feature_id: int, capacity: int) -> int:
        if self.slot_hasher is not None:
            return int(self.slot_hasher(feature_id, capacity)) % capacity
        return default_slot_hash(feature_id, capacity)

    def row_for(self, feature_id: int, create: bool = True) -> int:
        feature_id = int(feature_id)
        slot = self._slot(feature_id, self.capacity)
        while True:
            row = int(self.slot_rows[slot])
            if row == -1:
                if not create:
                    return -1
                if self.size + 1 > self.capacity * 0.75:
                    new_capacity = max(
                        self.capacity + 1,
                        math.ceil(self.capacity * 1.5),
                    )
                    old_slots = self.slot_rows
                    self.capacity = new_capacity
                    self.slot_rows = array("i", [-1]) * new_capacity
                    for old_row in range(self.size):
                        old_id = int(self.ids[old_row])
                        rehash_slot = self._slot(old_id, new_capacity)
                        while True:
                            occupant = int(self.slot_rows[rehash_slot])
                            if occupant == -1:
                                self.slot_rows[rehash_slot] = old_row
                                break
                            rehash_slot = (rehash_slot + 1) % new_capacity
                    slot = self._slot(feature_id, self.capacity)
                    continue

                new_row = self.size
                self.ids.append(feature_id)
                self.counts.append(0)
                self.gradient_rows.append([0.0] * self.dim)
                self.table_rows.append(-1)
                self.slot_rows[slot] = new_row
                self.size += 1
                return new_row
            if int(self.ids[row]) == feature_id:
                return row
            self.probe_steps += 1
            slot = (slot + 1) % self.capacity

    def finalize_gradients(self) -> array:
        """Flatten Python accumulator rows into the compact typed gradient array."""
        if len(self.grads) != self.size * self.dim:
            flattened = array(self.grad_dtype)
            for row in self.gradient_rows:
                flattened.extend(row)
            self.grads = flattened
            self.gradient_rows.clear()
        return self.grads


def array_buffer_bytes(values: array) -> int:
    return values.buffer_info()[1] * values.itemsize
