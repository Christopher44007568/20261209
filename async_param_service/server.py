"""Bounded-staleness parameter server.

Concurrency model: a single internal lock guards every mutation.  All state
changes are therefore serialized and ordered.  Each applied update advances
a monotonically increasing global version inside a monotonically increasing
epoch.  Staleness is measured in applied versions, which makes the bound
exact and independent of worker scheduling.
"""

from __future__ import annotations

import threading
from collections import OrderedDict
from dataclasses import dataclass

from .exceptions import (
    DuplicateUpdateError,
    EpochExpiredError,
    IntegrityViolationError,
    ReplayCacheFullError,
    RollbackRejectedError,
    StaleUpdateError,
)
from .vectors import Vector, axpy, copy


@dataclass
class ServerMetrics:
    """Counters that make every submitted update fully traceable."""

    applied: int = 0
    duplicates_rejected: int = 0
    stale_rejected: int = 0
    rollbacks_rejected: int = 0
    epoch_rejected: int = 0
    replay_evictions: int = 0
    snapshots_taken: int = 0
    epochs_started: int = 0

    @property
    def rejected(self) -> int:
        return (
            self.duplicates_rejected
            + self.stale_rejected
            + self.rollbacks_rejected
            + self.epoch_rejected
        )


@dataclass
class Snapshot:
    epoch: int
    version: int
    params: Vector


@dataclass
class _ReplayEntry:
    epoch: int
    base_version: int


class ParameterServer:
    """Thread-safe parameter store with exact bounded-staleness semantics."""

    def __init__(
        self,
        params: Vector | list[float],
        staleness: int,
        replay_capacity: int | None = None,
        snapshot_capacity: int | None = None,
    ) -> None:
        if staleness < 0:
            raise ValueError("staleness must be non-negative")
        self._params = copy(params)
        self._dim = len(self._params)
        self._staleness = staleness
        minimum_replay = max(staleness + 1, 1)
        self._minimum_replay = minimum_replay
        # The cache budget is twice the active parameter count.  Full
        # snapshots are parameter-sized; replay entries are metadata-only and
        # charged as a single 64-bit slot.  The replay cache must hold at
        # least staleness + 1 identities, so snapshot count is derived from
        # whatever budget remains (zero snapshots is valid: the protocol keys
        # staleness on versions, not on cached parameter copies).
        if snapshot_capacity is None:
            affordable = (2 * self._dim - minimum_replay) // max(self._dim, 1)
            self._snapshot_capacity = max(0, min(2, affordable))
        else:
            if snapshot_capacity < 0 or snapshot_capacity > 2:
                raise ValueError(
                    "snapshot_capacity must be between 0 and 2"
                )
            self._snapshot_capacity = snapshot_capacity
        while self._snapshot_capacity > 0 and (
            self._snapshot_capacity * self._dim + minimum_replay > 2 * self._dim
        ):
            self._snapshot_capacity -= 1
        replay_budget = 2 * self._dim - (
            self._snapshot_capacity * self._dim
        )
        if replay_capacity is None:
            self._replay_capacity = max(minimum_replay, replay_budget)
        else:
            self._replay_capacity = min(replay_capacity, replay_budget)
        if self._replay_capacity < minimum_replay:
            raise ValueError(
                "replay_capacity must be at least staleness + 1 so every "
                "in-flight update identity remains deducible"
            )
        if self._snapshot_capacity * self._dim + self._replay_capacity > (
            2 * self._dim
        ):  # pragma: no cover - defensive
            raise ValueError("cache configuration exceeds 2x memory budget")
        self._lock = threading.Lock()
        self._epoch = 0
        self._version = 0
        self._replay: OrderedDict[object, _ReplayEntry] = OrderedDict()
        self._snapshots: OrderedDict[tuple[int, int], Snapshot] = OrderedDict()
        self.metrics = ServerMetrics()

    # ------------------------------------------------------------------ state
    @property
    def dim(self) -> int:
        return self._dim

    @property
    def staleness(self) -> int:
        return self._staleness

    @property
    def epoch(self) -> int:
        with self._lock:
            return self._epoch

    @property
    def version(self) -> int:
        with self._lock:
            return self._version

    def current(self) -> tuple[int, int, Vector]:
        """Return ``(epoch, version, defensive parameter copy)``."""
        with self._lock:
            return self._epoch, self._version, copy(self._params)

    # --------------------------------------------------------------- snapshots
    def snapshot(self) -> Snapshot:
        """Capture a bounded, immutable parameter snapshot."""
        with self._lock:
            snap = Snapshot(self._epoch, self._version, copy(self._params))
            key = (snap.epoch, snap.version)
            self._snapshots[key] = snap
            self._snapshots.move_to_end(key)
            while len(self._snapshots) > self._snapshot_capacity:
                self._snapshots.popitem(last=False)
            self.metrics.snapshots_taken += 1
            self._enforce_memory_budget_locked()
            return snap

    def get_snapshot(self, epoch: int, version: int) -> Snapshot | None:
        with self._lock:
            return self._snapshots.get((epoch, version))

    # -------------------------------------------------------------- push path
    def push_delta(
        self,
        update_id: object,
        epoch: int,
        base_version: int,
        delta: Vector | list[float],
    ) -> tuple[int, int]:
        """Apply one delta update exactly once.

        Returns the resulting ``(epoch, version)``.

        Raises:
            EpochExpiredError: the update targets a superseded epoch.
            StaleUpdateError: the base version violates the staleness bound.
            DuplicateUpdateError: the identity was already applied.
        """
        if len(delta) != self._dim:
            raise ValueError("delta dimension does not match parameters")
        with self._lock:
            self._check_epoch(epoch)
            self._check_duplicate(update_id)
            self._check_staleness(epoch, base_version)
            self._admit_replay(update_id, epoch, base_version)
            self._enforce_memory_budget_locked()
            axpy(self._params, delta)
            self._version += 1
            self.metrics.applied += 1
            return self._epoch, self._version

    def push_full(
        self,
        update_id: object,
        epoch: int,
        base_version: int,
        candidate: Vector | list[float],
    ) -> tuple[int, int]:
        """Full-parameter write with rollback protection.

        A full write is accepted only when it is based on the latest
        version of the same epoch.  Older workers therefore can never
        overwrite newer parameters with stale state.
        """
        if len(candidate) != self._dim:
            raise ValueError("candidate dimension does not match parameters")
        with self._lock:
            self._check_epoch(epoch)
            self._check_duplicate(update_id)
            if base_version != self._version or epoch != self._epoch:
                self.metrics.rollbacks_rejected += 1
                raise RollbackRejectedError(
                    f"full write based on epoch={epoch} version="
                    f"{base_version} cannot replace epoch={self._epoch} "
                    f"version={self._version}"
                )
            self._admit_replay(update_id, epoch, base_version)
            self._enforce_memory_budget_locked()
            self._params = copy(candidate)
            self._version += 1
            self.metrics.applied += 1
            return self._epoch, self._version

    # --------------------------------------------------------- version switch
    def switch_epoch(
        self,
        new_params: Vector | list[float] | None = None,
        *,
        reset_version: bool = True,
    ) -> int:
        """Switch parameters to a new epoch and invalidate stale replay state.

        All updates tagged with the previous epoch become invalid, which
        guarantees that workers cannot write old-epoch data into the new
        parameter version.
        """
        with self._lock:
            if new_params is not None and len(new_params) != self._dim:
                raise ValueError("new_params dimension mismatch")
            self._epoch += 1
            if reset_version:
                self._version = 0
            if new_params is not None:
                self._params = copy(new_params)
            self._replay.clear()
            self._snapshots.clear()
            snap = Snapshot(self._epoch, self._version, copy(self._params))
            self._snapshots[(snap.epoch, snap.version)] = snap
            self.metrics.epochs_started += 1
            return self._epoch

    def rollback_to_snapshot(self, snapshot: Snapshot) -> int:
        """Roll back to an explicit snapshot under a fresh epoch."""
        with self._lock:
            self._epoch += 1
            self._version = snapshot.version
            self._params = copy(snapshot.params)
            self._replay.clear()
            self._snapshots.clear()
            key = (self._epoch, self._version)
            self._snapshots[key] = Snapshot(
                self._epoch, self._version, copy(self._params)
            )
            self.metrics.epochs_started += 1
            return self._epoch

    # ------------------------------------------------------------ memory view
    def memory_slots(self) -> dict[str, int]:
        """Report cache footprint measured in 64-bit parameter slots.

        ``total_cached`` must never exceed twice the active parameter count
        (see :meth:`within_memory_budget`).
        """
        with self._lock:
            return self._memory_slots_locked()

    def _memory_slots_locked(self) -> dict[str, int]:
        snapshot_slots = sum(
            len(snap.params) for snap in self._snapshots.values()
        )
        # Metadata-only entry: identity plus epoch/version bookkeeping is
        # charged as one 64-bit slot; parameter-sized payloads are never
        # retained in the replay cache.
        replay_slots = len(self._replay)
        return {
            "active_params": self._dim,
            "snapshot_slots": snapshot_slots,
            "replay_slots": replay_slots,
            "total_cached": snapshot_slots + replay_slots,
            "budget": 2 * self._dim,
        }

    def within_memory_budget(self) -> bool:
        slots = self.memory_slots()
        return slots["total_cached"] <= slots["budget"]

    def _enforce_memory_budget_locked(self) -> None:
        slots = self._memory_slots_locked()
        if slots["total_cached"] > slots["budget"]:  # pragma: no cover
            raise IntegrityViolationError(
                "cache memory exceeded 2x active parameter budget: "
                f"{slots['total_cached']} > {slots['budget']}"
            )

    def replay_size(self) -> int:
        with self._lock:
            return len(self._replay)

    def snapshot_size(self) -> int:
        with self._lock:
            return len(self._snapshots)

    # ------------------------------------------------------------- internals
    def _check_epoch(self, epoch: int) -> None:
        if epoch != self._epoch:
            self.metrics.epoch_rejected += 1
            raise EpochExpiredError(
                f"update epoch {epoch} != current epoch {self._epoch}"
            )

    def _check_duplicate(self, update_id: object) -> None:
        if update_id in self._replay:
            self.metrics.duplicates_rejected += 1
            raise DuplicateUpdateError(
                f"update {update_id!r} was already applied"
            )

    def _check_staleness(self, epoch: int, base_version: int) -> None:
        if base_version < 0 or base_version > self._version:
            self.metrics.stale_rejected += 1
            raise StaleUpdateError(
                f"base version {base_version} outside [0, {self._version}]"
            )
        if self._version - base_version > self._staleness:
            self.metrics.stale_rejected += 1
            raise StaleUpdateError(
                f"staleness {self._version - base_version} exceeds bound "
                f"{self._staleness}"
            )

    def _admit_replay(
        self, update_id: object, epoch: int, base_version: int
    ) -> None:
        # LRU eviction.  Entries at/under the staleness horizon are still
        # deducible, so we only evict strictly older identities.
        horizon = self._version - self._staleness
        while len(self._replay) >= self._replay_capacity:
            oldest_id, oldest = next(iter(self._replay.items()))
            if (
                oldest.epoch == self._epoch
                and oldest.base_version >= horizon
            ):
                raise ReplayCacheFullError(
                    "replay cache is full of still-deducible updates; "
                    "increase replay_capacity"
                )
            self._replay.popitem(last=False)
            self.metrics.replay_evictions += 1
        self._replay[update_id] = _ReplayEntry(epoch, base_version)
        self._replay.move_to_end(update_id)
